"""Restore exact FBX control-point sharing without changing any corner attributes.

This deliberately supports the inspected native Emil ASCII export. It rejects
unknown geometry layers or deformers instead of guessing their index domains.
Only control-point arrays, polygon indices, cluster entries, and the equivalent
ByPolygonVertex representation of direct corner attributes are rewritten.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re


PROJECT = Path(__file__).resolve().parents[1]
EXPECTED_POINTS = 11141
QUOTED_OR_COMMENT = re.compile(r'"(?:[^"\\]|\\.)*"|;[^\r\n]*')
NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z')


@dataclass
class Node:
    name: str
    start: int
    opening: int
    closing: int = -1
    children: list = field(default_factory=list)


def parse_nodes(text):
    """Match braces outside strings/comments while retaining original offsets."""
    masked = QUOTED_OR_COMMENT.sub(lambda match:" "*len(match[0]),text)
    nodes,stack = [],[]
    for match in re.finditer(r'[{}]',masked):
        position = match.start()
        if match[0]=="{":
            start = text.rfind("\n",0,position)+1
            header = re.fullmatch(r'\s*([A-Za-z_]\w*)\s*:\s*.*',text[start:position])
            if header is None:
                raise ValueError("Unsupported FBX block header at offset "+str(position))
            node = Node(header[1],start,position)
            if stack: stack[-1].children.append(node)
            nodes.append(node)
            stack.append(node)
        else:
            if not stack: raise ValueError("Unbalanced FBX closing brace")
            stack.pop().closing = position
    if stack: raise ValueError("Unclosed FBX blocks")
    return nodes


def child(node,name,required=True):
    values = [value for value in node.children if value.name==name]
    if len(values)>1 or required and len(values)!=1:
        raise ValueError("Expected one "+node.name+"/"+name)
    return values[0] if values else None


def array(text,node):
    if node.children: raise ValueError("Unexpected nested array block: "+node.name)
    header = re.search(r'\*(\d+)\s*$',text[node.start:node.opening])
    body = text[node.opening+1:node.closing]
    data = re.fullmatch(r'\s*a:\s*(.*?)\s*',body,re.DOTALL)
    if header is None or data is None: raise ValueError("Unsupported array: "+node.name)
    tokens = [value.strip() for value in data[1].split(",")] if data[1] else []
    if len(tokens)!=int(header[1]) or any(not NUMBER.fullmatch(value) for value in tokens):
        raise ValueError("Array count or numeric tokens are invalid: "+node.name)
    if any(not math.isfinite(float(value)) for value in tokens):
        raise ValueError("Non-finite array value: "+node.name)
    return tokens,(node.start+header.start(1),node.start+header.end(1)),(
        node.opening+1+data.start(1),node.opening+1+data.end(1))


def integers(tokens,label):
    if any(re.fullmatch(r'-?\d+',value) is None for value in tokens):
        raise ValueError("Expected integer indices in "+label)
    return list(map(int,tokens))


def object_header(text,node):
    match = re.fullmatch(r'\s*\w+:\s*(\d+),\s*"([^"]*)",\s*"([^"]*)"\s*',text[node.start:node.opening])
    if match is None: raise ValueError("Unsupported object header: "+node.name)
    return int(match[1]),match[2],match[3]


def scalar(text,node,name):
    match = re.search(r'(?m)^\s*'+re.escape(name)+r':\s*"([^"]*)"',text[node.opening+1:node.closing])
    if match is None: raise ValueError("Missing "+node.name+"/"+name)
    return match[1],(node.opening+1+match.start(1),node.opening+1+match.end(1))


def topology(text,nodes):
    meshes = [node for node in nodes if node.name=="Geometry"]
    if len(meshes)!=1 or object_header(text,meshes[0])[2]!="Mesh":
        raise ValueError("Expected exactly one native exported mesh and no shapes")
    mesh = meshes[0]
    allowed = {"Vertices","PolygonVertexIndex","LayerElementNormal","LayerElementColor",
               "LayerElementUV","LayerElementMaterial","Layer"}
    unknown = {node.name for node in mesh.children}-allowed
    if unknown: raise ValueError("Unsupported geometry index domains: "+str(sorted(unknown)))
    vertices = array(text,child(mesh,"Vertices"))[0]
    if len(vertices)%3: raise ValueError("Vertex coordinates are not triples")
    encoded = integers(array(text,child(mesh,"PolygonVertexIndex"))[0],"PolygonVertexIndex")
    decoded = [value if value>=0 else -value-1 for value in encoded]
    count = len(vertices)//3
    if not decoded or min(decoded)<0 or max(decoded)>=count or encoded[-1]>=0:
        raise ValueError("Polygon control-point indices are out of range or unterminated")
    polygons,begin = [],0
    for index,value in enumerate(encoded):
        if value<0:
            if index-begin+1<3: raise ValueError("An input polygon has fewer than three corners")
            polygons.append((begin,index+1))
            begin = index+1
    return mesh,vertices,encoded,decoded,polygons


def clusters(text,nodes,count):
    deformers = [node for node in nodes if node.name=="Deformer"]
    result = []
    for node in deformers:
        identifier,_,kind = object_header(text,node)
        if kind=="Skin": continue
        if kind!="Cluster": raise ValueError("Unsupported indexed deformer: "+kind)
        unknown = {item.name for item in node.children}-{"Indexes","Weights","Transform","TransformLink"}
        if unknown: raise ValueError("Unsupported cluster arrays: "+str(sorted(unknown)))
        index_node,weight_node = child(node,"Indexes",False),child(node,"Weights",False)
        if (index_node is None)!=(weight_node is None): raise ValueError("Incomplete cluster influence arrays")
        indices = integers(array(text,index_node)[0],"Cluster/Indexes") if index_node else []
        weights = array(text,weight_node)[0] if weight_node else []
        if len(indices)!=len(weights) or len(indices)!=len(set(indices)):
            raise ValueError("Cluster has inconsistent or duplicate original indices")
        if indices and (min(indices)<0 or max(indices)>=count): raise ValueError("Cluster index out of range")
        result.append((identifier,node,indices,weights))
    if len(result)!=87: raise ValueError("The native source must retain all 87 bone clusters")
    return result


def weight_signatures(cluster_data,count):
    result = [[] for _ in range(count)]
    for identifier,_,indices,weights in cluster_data:
        for index,weight in zip(indices,weights): result[index].append((identifier,weight))
    return [tuple(value) for value in result]


def corner_attributes(text,mesh,decoded,count):
    result = []
    for kind,name,width in (("LayerElementNormal","Normals",3),("LayerElementColor","Colors",4),("LayerElementUV","UV",2)):
        layers = [node for node in mesh.children if node.name==kind]
        if len(layers)!=1: raise ValueError("Expected exactly one native "+kind)
        layer = layers[0]
        if {value.name for value in layer.children}!={name}:
            raise ValueError("Unsupported direct/indexed attribute layer: "+kind)
        mapping,mapping_span = scalar(text,layer,"MappingInformationType")
        reference,_ = scalar(text,layer,"ReferenceInformationType")
        if reference!="Direct" or mapping not in ("ByVertice","ByPolygonVertex"):
            raise ValueError("Unsupported attribute mapping/reference: "+kind+" "+mapping+"/"+reference)
        data = array(text,child(layer,name))[0]
        expected = count if mapping=="ByVertice" else len(decoded)
        if len(data)!=expected*width: raise ValueError("Attribute size disagrees with its mapping: "+kind)
        corners = [token for index in decoded for token in data[index*width:(index+1)*width]] if mapping=="ByVertice" else data
        result.append((name,layer,mapping,mapping_span,corners))
    material = child(mesh,"LayerElementMaterial")
    if scalar(text,material,"MappingInformationType")[0]!="ByPolygon":
        raise ValueError("Only unchanged per-polygon material assignment is supported")
    if scalar(text,material,"ReferenceInformationType")[0]!="IndexToDirect":
        raise ValueError("Unexpected material reference mode")
    return result


def rewrite(text,edits):
    edits = sorted(edits,key=lambda value:value[0])
    if any(a[1]>b[0] for a,b in zip(edits,edits[1:])): raise ValueError("Overlapping FBX replacements")
    result = text
    for start,end,value,_ in reversed(edits): result = result[:start]+value+result[end:]
    digest,unchanged,cursor,output_cursor = hashlib.sha256(),0,0,0
    for start,end,value,_ in edits+[(len(text),len(text),"","end")]:
        original = text[cursor:start]
        if result[output_cursor:output_cursor+len(original)]!=original:
            raise RuntimeError("Text outside the declared replacements changed")
        encoded = original.encode("utf-8")
        digest.update(encoded); unchanged += len(encoded)
        cursor,output_cursor = end,output_cursor+len(original)+len(value)
    return result,digest.hexdigest(),unchanged


def matrix_digest(text,nodes):
    selected = [node for node in nodes if node.name in ("Matrix","Transform","TransformLink")]
    digest = hashlib.sha256()
    for node in selected: digest.update(text[node.start:node.closing+1].encode("utf-8"))
    return digest.hexdigest(),dict(Counter(node.name for node in selected))


def restore_sharing(source,destination,expected_points=EXPECTED_POINTS):
    """Weld exact native identities; None measures the count for another Emil surface."""
    if expected_points is not None and (type(expected_points) is not int or expected_points<1):
        raise ValueError("Expected control-point count must be positive or None")
    source,destination = Path(source).resolve(),Path(destination).resolve()
    if source==destination: raise ValueError("Never overwrite the original source FBX")
    original = source.read_bytes()
    source_sha = hashlib.sha256(original).hexdigest()
    text = original.decode("utf-8")
    if not text.startswith("; FBX 7."): raise ValueError("Expected the native ASCII FBX export")
    nodes = parse_nodes(text)
    mesh,vertices,encoded,decoded,polygons = topology(text,nodes)
    count = len(vertices)//3
    cluster_data = clusters(text,nodes,count)
    signatures = weight_signatures(cluster_data,count)
    groups,representatives,remap = {},[],[]
    for index in range(count):
        # Native SDK ASCII formatting is canonical in this file. Token identity
        # is stricter than approximate float matching, including signed zero.
        key = (tuple(vertices[index*3:(index+1)*3]),signatures[index])
        if key not in groups:
            groups[key] = len(representatives)
            representatives.append(index)
        remap.append(groups[key])
    if expected_points is not None and len(representatives)!=expected_points:
        raise RuntimeError(f"Exact position/weight sharing produced {len(representatives)} points; expected {expected_points}")
    if any(len({remap[decoded[index]] for index in range(begin,end)})<3 for begin,end in polygons):
        raise RuntimeError("Restoring sharing would collapse a polygon")
    attributes = corner_attributes(text,mesh,decoded,count)
    edits = []
    def replace_array(node,tokens,label):
        _,count_span,payload_span = array(text,node)
        newline = "\r\n" if "\r\n" in text else "\n"
        indent = re.match(r'[ \t]*',text[node.start:node.opening])[0]+"\t"
        rows = [",".join(tokens[index:index+32]) for index in range(0,len(tokens),32)]
        payload = (","+newline+indent).join(rows)
        edits.append((*count_span,str(len(tokens)),label+"/count"))
        edits.append((*payload_span,payload,label+"/values"))
    new_vertices = [token for index in representatives for token in vertices[index*3:(index+1)*3]]
    replace_array(child(mesh,"Vertices"),new_vertices,"Vertices")
    new_encoded = [str(remap[index] if old>=0 else -remap[index]-1) for old,index in zip(encoded,decoded)]
    replace_array(child(mesh,"PolygonVertexIndex"),new_encoded,"PolygonVertexIndex")
    for name,layer,mapping,span,corners in attributes:
        if mapping=="ByVertice":
            edits.append((*span,"ByPolygonVertex",name+"/mapping"))
            replace_array(child(layer,name),corners,name)
    cluster_records = []
    for identifier,node,indices,weights in cluster_data:
        if not indices: continue
        selected = {}
        for index,weight in zip(indices,weights):
            new_index = remap[index]
            if new_index in selected and selected[new_index]!=weight:
                raise RuntimeError("Different exact cluster weights cannot share one control point")
            selected.setdefault(new_index,weight)  # Keep the first; never sum.
        replace_array(child(node,"Indexes"),list(map(str,selected)),str(identifier)+"/Indexes")
        replace_array(child(node,"Weights"),list(selected.values()),str(identifier)+"/Weights")
        cluster_records.append({"cluster_id":identifier,"original_entries":len(indices),"shared_entries":len(selected)})
    output,untouched_sha,untouched_bytes = rewrite(text,edits)
    after_nodes = parse_nodes(output)
    after_mesh,after_vertices,after_encoded,after_decoded,after_polygons = topology(output,after_nodes)
    after_clusters = clusters(output,after_nodes,len(representatives))
    after_signatures = weight_signatures(after_clusters,len(representatives))
    if after_polygons!=polygons or [value<0 for value in after_encoded]!=[value<0 for value in encoded]:
        raise RuntimeError("Polygon count, winding or terminal-index signs changed")
    if after_decoded!=[remap[index] for index in decoded]: raise RuntimeError("Incorrect polygon remap")
    for old,new in zip(decoded,after_decoded):
        if vertices[old*3:(old+1)*3]!=after_vertices[new*3:(new+1)*3] or signatures[old]!=after_signatures[new]:
            raise RuntimeError("A corner coordinate or its exact full skin weights changed")
    after_attributes = corner_attributes(output,after_mesh,after_decoded,len(representatives))
    if [(name,corners) for name,_,_,_,corners in after_attributes]!=[(name,corners) for name,_,_,_,corners in attributes]:
        raise RuntimeError("A corner normal, UV or color changed")
    before_matrices,before_counts = matrix_digest(text,nodes)
    if matrix_digest(output,after_nodes)!=(before_matrices,before_counts): raise RuntimeError("Rig/bind-pose matrices changed")
    if before_counts!={"Matrix":90,"Transform":87,"TransformLink":87}:
        raise RuntimeError("The inspected 87-bone source rig/matrix counts were not preserved")
    if source.read_bytes()!=original: raise RuntimeError("The original FBX changed while restoring sharing")
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary = destination.with_suffix(destination.suffix+".tmp")
    data = output.encode("utf-8")
    temporary.write_bytes(data)
    temporary.replace(destination)
    report = {"source":str(source),"source_sha256":source_sha,"source_bytes":len(original),
        "output":str(destination),"output_sha256":hashlib.sha256(data).hexdigest(),"output_bytes":len(data),
        "original_control_points":count,"shared_control_points":len(representatives),
        "expected_shared_control_points":expected_points,
        "polygon_count":len(polygons),"polygon_corners":len(decoded),"bone_clusters":len(cluster_data),
        "nonempty_clusters":len(cluster_records),"clusters":cluster_records,
        "weld_rule":"Exact coordinate token triples AND exact complete bone-cluster weight token tuples; no tolerance",
        "cluster_deduplication":"Keep first identical weight for each remapped control point; no summing",
        "corner_layers":[{"array":name,"original_mapping":mapping,"output_mapping":"ByPolygonVertex",
                          "reference":"Direct","corner_values_preserved":True} for name,_,mapping,_,_ in attributes],
        "coordinates_unchanged":True,"exact_skin_weights_unchanged":True,"polygon_corner_order_unchanged":True,
        "materials_and_connections_verbatim":True,"rig_matrices_verbatim":True,
        "rig_matrix_sha256":before_matrices,"rig_matrix_counts":before_counts,
        "untouched_text_sha256":untouched_sha,"untouched_text_bytes":untouched_bytes,
        "edits":[{"start":start,"end":end,"replacement_characters":len(value),"field":label}
                 for start,end,value,label in sorted(edits)],
        "source_unchanged":hashlib.sha256(source.read_bytes()).hexdigest()==source_sha,
        "scope":"Restore source control-point sharing only; no coordinate, corner-attribute, material or rig sculpting; native import remains to validate"}
    if not report["source_unchanged"]: raise RuntimeError("Source FBX changed after output write")
    provenance = destination.with_suffix(destination.suffix+".provenance.json")
    provenance.write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=PROJECT/".cache/unreal/skin-source-ascii.fbx")
    parser.add_argument("--output",type=Path,default=PROJECT/".cache/unreal/skin-right-welded.fbx")
    parser.add_argument("--expected-points",type=int,default=EXPECTED_POINTS,
                        help="Required exact shared count; defaults to the verified skin's11141")
    parser.add_argument("--auto-count",action="store_true",
                        help="Measure exact position/weight identities for another Emil surface")
    args = parser.parse_args()
    result = restore_sharing(args.source,args.output,None if args.auto_count else args.expected_points)
    print(json.dumps({name:result[name] for name in ("output","source_sha256","output_sha256","original_control_points",
        "shared_control_points","polygon_count","polygon_corners","source_unchanged","rig_matrices_verbatim")},indent=2))


if __name__=="__main__":
    main()
