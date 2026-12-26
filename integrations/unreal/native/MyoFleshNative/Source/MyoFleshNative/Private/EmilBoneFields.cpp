#include "EmilBoneFields.h"
#include "EmilBoneFieldsInternal.h"
#include "Async/ParallelFor.h"
#include "DynamicMesh/DynamicMeshAABBTree3.h"
#include "Spatial/FastWinding.h"
#include "Components/StaticMeshComponent.h"

TUniquePtr<Chaos::FLevelSet> BuildEmilBoneField(const TArray<FVector>& Vertices,
    const TArray<int32>& Triangles, const FTransform& GridToSource, double SpacingCm, FString& Error)
{
    using namespace Chaos;
    if (Vertices.Num()<4 || Vertices.Num()>30000 || Triangles.Num()%3 || Triangles.Num()>180000 ||
        !FMath::IsFinite(SpacingCm) || SpacingCm<.01 || SpacingCm>.1 || !GridToSource.GetScale3D().Equals(FVector::OneVector,1e-8))
    { Error=TEXT("Invalid bounded bone field input");return nullptr; }
    UE::Geometry::FDynamicMesh3 Mesh;
    FBox Bounds(ForceInit);
    for (int32 I=0;I<Vertices.Num();++I)
    {
        const FVector P=GridToSource.InverseTransformPosition(Vertices[I]);
        if (P.ContainsNaN()) { Error=TEXT("Nonfinite source point");return nullptr; }
        Mesh.AppendVertex(P);Bounds+=P;
    }
    Bounds=Bounds.ExpandBy(3*SpacingCm);
    const FVector Size=Bounds.GetSize();
    const TVector<int32,3> Counts(FMath::CeilToInt(Size.X/SpacingCm),FMath::CeilToInt(Size.Y/SpacingCm),FMath::CeilToInt(Size.Z/SpacingCm));
    const int64 Cells=int64(Counts.X)*Counts.Y*Counts.Z;
    if (Cells<8 || Cells>12000000) { Error=TEXT("Bone field grid exceeds the explicit 12M-cell budget; no automatic coarsening");return nullptr; }
    for (int32 I=0;I<Triangles.Num();I+=3)
    {
        for (int32 J=0;J<3;++J) if (!Vertices.IsValidIndex(Triangles[I+J]))
        { Error=TEXT("Invalid source triangle index");return nullptr; }
        if (Mesh.AppendTriangle(Triangles[I],Triangles[I+1],Triangles[I+2])<0)
        { Error=TEXT("Source bone is not an oriented manifold triangle mesh");return nullptr; }
    }
    if (!Mesh.IsClosed()) { Error=TEXT("A source bone collision mesh is open");return nullptr; }
    UE::Geometry::FDynamicMeshAABBTree3 Tree(&Mesh,true);
    const UE::Geometry::TFastWindingTree<UE::Geometry::FDynamicMesh3> Winding(&Tree,true);
    TUniformGrid<FReal,3> Grid(FVec3(Bounds.Min),FVec3(Bounds.Max),Counts,0);
    TArrayND<FReal,3> Phi(Grid);
    // Sample the original triangles with UE's native BVH and winding tree.
    // Avoid FLevelSet's mesh constructor: its FMM re-Heapifies the whole
    // frontier after every cell, which is impractical on this dense grid.
    ParallelFor(Counts.X,[&](int32 X)
    {
        for (int32 Y=0;Y<Counts.Y;++Y) for (int32 Z=0;Z<Counts.Z;++Z)
        {
            const TVec3<int32> Index(X,Y,Z);
            const FVector3d P(Grid.MinCorner()+Grid.Dx()*FVec3(X+.5,Y+.5,Z+.5));
            double DistanceSquared;
            Tree.FindNearestTriangle(P,DistanceSquared);
            Phi(Index)=FMath::Sqrt(DistanceSquared)*(FMath::Abs(Winding.FastWindingNumber(P))>.5?-1.:1.);
        }
    });
    return MakeUnique<FLevelSet>(MoveTemp(Grid),MoveTemp(Phi),0);
}

UEmilBoneFieldsComponent::UEmilBoneFieldsComponent(const FObjectInitializer& ObjectInitializer):Super(ObjectInitializer) {}

bool UEmilBoneFieldsComponent::ConfigureField(UStaticMeshComponent* Body, const TArray<FVector>& Vertices,
    const TArray<int32>& Triangles, const FTransform& GridToSource, double SpacingCm)
{
    if (!IsInGameThread() || !Body || GetWorld()->IsGameWorld() || Fields.Num()>=3) return false;
    for (const auto& Field:Fields) if (Field.Body==Body) return false;
    auto& Field=Fields.AddDefaulted_GetRef();
    Field.Body=Body;Field.Vertices=Vertices;Field.Triangles=Triangles;
    Field.GridToSource=GridToSource;Field.SpacingCm=SpacingCm;
    AddStaticMeshComponent(Body);return true;
}

UDeformablePhysicsComponent::FDataMapValue UEmilBoneFieldsComponent::NewDeformableData()
{
    using namespace Chaos::Softs;
    TArray<FCollisionObjectAddedBodies> Added;
    TArray<FCollisionObjectRemovedBodies> Removed;
    TArray<FCollisionObjectUpdatedBodies> Updated;
    for (auto* Body:AddedBodies)
    {
        const auto* Source=Fields.FindByPredicate([Body](const auto& F){return F.Body==Body;});
        checkf(Source,TEXT("Missing explicit original bone field source"));
        FString Error;
        auto Field=BuildEmilBoneField(Source->Vertices,Source->Triangles,Source->GridToSource,Source->SpacingCm,Error);
        checkf(Field,TEXT("Bone level-set construction failed: %s"),*Error);
        const FTransform Transform=Source->GridToSource*Body->GetComponentTransform();
        CollisionBodiesPrevXf.FindOrAdd(Body)={Transform};
        Added.Emplace(FCollisionObjectKey(Body,ERigidCollisionShapeType::LevelSet,0),Transform,TEXT("Original bone native SDF"),Field.Release());
    }
    for (auto* Body:RemovedBodies)
    {
        Removed.Add({FCollisionObjectKey(Body,ERigidCollisionShapeType::Unknown,INDEX_NONE)});
        CollisionBodiesPrevXf.Remove(Body);
    }
    AddedBodies.Empty();RemovedBodies.Empty();
    for (const auto& Source:Fields)
    {
        if (!Source.Body || !CollisionBodies.Contains(Source.Body)) continue;
        const FTransform Transform=Source.GridToSource*Source.Body->GetComponentTransform();
        auto* Previous=CollisionBodiesPrevXf.Find(Source.Body);
        if (Previous && Previous->Num()==1 && !(*Previous)[0].Equals(Transform))
        {
            (*Previous)[0]=Transform;
            Updated.Add({FCollisionObjectKey(Source.Body,ERigidCollisionShapeType::LevelSet,0),Transform});
        }
    }
    return FDataMapValue(new FCollisionThreadingProxy::FCollisionsInputBuffer(Added,Removed,Updated,this));
}

AEmilBoneFieldsActor::AEmilBoneFieldsActor(const FObjectInitializer& ObjectInitializer)
    :Super(ObjectInitializer.SetDefaultSubobjectClass<UEmilBoneFieldsComponent>(TEXT("DeformableCollisionsComponent"))) {}
