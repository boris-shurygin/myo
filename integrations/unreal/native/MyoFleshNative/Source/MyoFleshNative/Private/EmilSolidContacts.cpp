#include "EmilSolidContacts.h"
#include "DynamicMesh/DynamicMeshAABBTree3.h"
#include "Spatial/FastWinding.h"
#include "Async/ParallelFor.h"

bool BuildEmilSolidPairs(const Chaos::Softs::FSolverParticles& Particles,
    const TArray<Chaos::TVec3<int32>>& Faces,const TArray<int32>& Geometry,
    const TMap<int32,double>& OutwardSigns,double Height,TArray<FEmilSolidPair>& Pairs)
{
    using namespace UE::Geometry;
    using FVec=Chaos::Softs::FSolverVec3;
    Pairs.Reset();
    TArray<int32> Groups;OutwardSigns.GetKeys(Groups);Groups.Sort();
    TArray<TArray<FEmilSolidPair>> ByGroup;ByGroup.SetNum(Groups.Num());
    TAtomic<bool> Valid(true);
    // Trees and winding data must use the current predicted particles, not
    // reference positions or the one-frame-late published boundary.
    ParallelFor(Groups.Num(),[&](int32 GroupIndex)
    {
        const int32 Group=Groups[GroupIndex];auto& GroupPairs=ByGroup[GroupIndex];
        FDynamicMesh3 Mesh;TArray<int32> LocalToSurface,SurfaceToLocal;
        SurfaceToLocal.Init(INDEX_NONE,Geometry.Num());FBox Bounds(ForceInit);
        for (int32 I=0;I<Geometry.Num();++I) if (Geometry[I]==Group)
        {
            const FVector3d P(Particles.GetP(I));
            if (P.ContainsNaN()) {Valid.Store(false);return;}
            SurfaceToLocal[I]=Mesh.AppendVertex(P);LocalToSurface.Add(I);Bounds+=P;
        }
        for (const auto& T:Faces) if (Geometry[T[0]]==Group)
            if (Mesh.AppendTriangle(SurfaceToLocal[T[0]],SurfaceToLocal[T[1]],SurfaceToLocal[T[2]])<0)
            {Valid.Store(false);return;}
        if (!Mesh.IsClosed()) {Valid.Store(false);return;}
        FDynamicMeshAABBTree3 Tree(&Mesh,true);
        const TFastWindingTree<FDynamicMesh3> Winding(&Tree,true);
        Bounds=Bounds.ExpandBy(Height);
        for (int32 I=0;I<Geometry.Num();++I)
        {
            if (Geometry[I]==Group) continue;
            const FVector3d P(Particles.GetP(I));
            if (P.ContainsNaN()) {Valid.Store(false);return;}
            if (!Bounds.IsInsideOrOn(P)) continue;
            double DistanceSquared;const int32 Face=Tree.FindNearestTriangle(P,DistanceSquared);
            if (Face<0) {Valid.Store(false);return;}
            const bool Inside=FMath::Abs(Winding.FastWindingNumber(P))>.5;
            const double Distance=FMath::Sqrt(DistanceSquared);
            if (!Inside && Distance>=Height) continue;
            const auto Query=TMeshQueries<FDynamicMesh3>::TriangleDistance(Mesh,Face,P);
            const auto T=Mesh.GetTriangle(Face);
            FEmilSolidPair Pair;
            Pair.Particles=Chaos::TVec4<int32>(I,LocalToSurface[T.A],LocalToSurface[T.B],LocalToSurface[T.C]);
            Pair.Bary=FVec(Query.TriangleBaryCoords);
            Pair.Normal=FVec(Distance>1e-10?(P-Query.ClosestTrianglePoint)*((Inside?-1.:1.)/Distance):
                Mesh.GetTriNormal(Face)*OutwardSigns.FindChecked(Group));
            const auto& V=Pair.Particles;
            if (Particles.InvM(V[0])+Particles.InvM(V[1])+Particles.InvM(V[2])+Particles.InvM(V[3])>0)
                GroupPairs.Add(Pair);
        }
    });
    // Independent read-only geometric queries run in parallel; concatenate
    // only afterwards, preserving the original group/particle apply order.
    if (!Valid.Load()) return false;
    for (auto& GroupPairs:ByGroup) Pairs.Append(MoveTemp(GroupPairs));
    return true;
}
