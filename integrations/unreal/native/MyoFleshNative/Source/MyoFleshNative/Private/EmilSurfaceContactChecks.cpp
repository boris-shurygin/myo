#include "EmilNativeChecks.h"
#include "EmilSurfaceContacts.h"
#include "HAL/IConsoleManager.h"
#include "ChaosFlesh/ChaosDeformableTetrahedralComponent.h"
#include "ChaosFlesh/ChaosDeformableSolverComponent.h"

namespace
{
TMap<TWeakObjectPtr<UDeformableSolverComponent>,TWeakPtr<FEmilSurfaceContacts>> SurfaceContacts;
}

FString UEmilNativeChecks::InstallSurfaceContact(UDeformableSolverComponent* Solver,UDeformableTetrahedralComponent* Component,
    const TArray<FVector>& Rest,const TArray<int32>& Triangles,double ThicknessCm,bool UseGIA,double Relaxation,bool StableOrder,int32 ProjectionPasses)
{
    const auto* ParallelRanges=IConsoleManager::Get().FindConsoleVariable(TEXT("p.Chaos.PBDEvolution.UseNestedParallelFor"));
    if (!ParallelRanges || ParallelRanges->GetInt()!=0)
        return TEXT("{\"error\":\"Shared-particle projection ranges must execute sequentially: set p.Chaos.PBDEvolution.UseNestedParallelFor 0 before FEM\"}");
    if (!IsInGameThread() || !Solver || !Component || Solver->IsComponentTickEnabled() || Solver->SolverTiming.bDoThreadedAdvance ||
        Rest.Num()<4 || Rest.Num()>200000 || Triangles.Num()%3 || !Triangles.Num() || Triangles.Num()>3000000 ||
        !FMath::IsFinite(ThicknessCm) || ThicknessCm<=0 || ThicknessCm>.2 || !FMath::IsFinite(Relaxation) || Relaxation<=0 || Relaxation>1 || ProjectionPasses<1 || ProjectionPasses>64)
        return TEXT("{\"error\":\"Invalid bounded synchronous surface-contact input\"}");
    auto Access=Solver->PhysicsThreadAccess();
    if (!Access() || !Access.GetEvolution() || !Access.GetProperties().bDoQuasistatics || SurfaceContacts.FindRef(Solver).IsValid())
        return TEXT("{\"error\":\"Expected initialized quasistatic solver without another surface-contact hook\"}");
    auto* Evolution=Access.GetEvolution();const auto& Particles=Evolution->Particles();
    if (int32(Particles.Size())!=Rest.Num()) return TEXT("{\"error\":\"Expected one contiguous owned tissue range\"}");
    for (int32 I=0;I<Rest.Num();++I) if (Access.GetObjectsMap()[I]!=Component || Rest[I].ContainsNaN())
        return TEXT("{\"error\":\"Unexpected tissue owner or invalid rest point\"}");
    TArray<Chaos::TVec3<int32>> Faces;
    for (int32 I=0;I<Triangles.Num();I+=3)
    {
        Chaos::TVec3<int32> T;
        for (int32 J=0;J<3;++J)
        {
            if (!Rest.IsValidIndex(Triangles[I+J])) return TEXT("{\"error\":\"Invalid native boundary index\"}");
            T[J]=Triangles[I+J];
        }
        if (FVector::CrossProduct(Rest[T[1]]-Rest[T[0]],Rest[T[2]]-Rest[T[0]]).SquaredLength()<1e-20)
            return TEXT("{\"error\":\"Degenerate reference boundary face\"}");
        Faces.Add(T);
    }
    auto Contact=MakeShared<FEmilSurfaceContacts>(Rest,MoveTemp(Faces),ThicknessCm,UseGIA,Relaxation,StableOrder,ProjectionPasses);
    const int32 Init=Evolution->AddConstraintInitRange(1,true);
    Evolution->ConstraintInits()[Init]=[Contact](auto& P,auto Dt){Contact->Init(P,Dt);};
    const int32 Rule=Evolution->AddPostCollisionConstraintRuleRange(1,true);
    Evolution->PostCollisionConstraintRules()[Rule]=[Contact](auto& P,auto Dt){Contact->Apply(P,Dt);};
    SurfaceContacts.Add(Solver,Contact);
    return Contact->Audit(Particles);
}

FString UEmilNativeChecks::SurfaceContactState(UDeformableSolverComponent* Solver)
{
    if (!IsInGameThread() || !Solver || Solver->IsComponentTickEnabled() || Solver->SolverTiming.bDoThreadedAdvance)
        return TEXT("{\"error\":\"Pause synchronous solver before contact readback\"}");
    auto Contact=SurfaceContacts.FindRef(Solver).Pin();auto Access=Solver->PhysicsThreadAccess();
    if (!Contact || !Access() || !Access.GetEvolution()) return TEXT("{\"error\":\"No owned surface contact\"}");
    return Contact->Audit(Access.GetEvolution()->Particles());
}

FString UEmilNativeChecks::ConfigureVolumeInterContacts(UDeformableSolverComponent* Solver,const TArray<int32>& VertexGeometry)
{
    if (!IsInGameThread() || !Solver || Solver->IsComponentTickEnabled() || Solver->SolverTiming.bDoThreadedAdvance)
        return TEXT("{\"error\":\"Pause initialized synchronous solver before volume contact configuration\"}");
    auto Contact=SurfaceContacts.FindRef(Solver).Pin();auto Access=Solver->PhysicsThreadAccess();
    if (!Contact || !Access() || !Access.GetEvolution() || !Contact->ConfigureVolumeInterContacts(VertexGeometry))
        return TEXT("{\"error\":\"Invalid closed-volume geometry labels or no owned surface contact\"}");
    return Contact->Audit(Access.GetEvolution()->Particles());
}

FString UEmilNativeChecks::SurfaceContactFixture(bool PinFirstTriangle,double Relaxation,bool StableOrder)
{
    using namespace Chaos;
    using namespace Chaos::Softs;
    // The rest sheets are separated. Only the diagnostic pose brings them
    // within 2*0.02cm; rest-proximity exclusions must not erase the contact.
    const TArray<FVector> Rest={FVector(0,0,0),FVector(2,0,0),FVector(0,2,0),
        FVector(.25,.25,1),FVector(1.25,.25,1),FVector(.25,1.25,1),FVector(.5,.5,1)};
    FSolverParticles Particles;Particles.AddParticles(Rest.Num());
    for (int32 I=0;I<Rest.Num();++I)
    {
        FVector P=Rest[I];if (I>=3) P.Z=.01;
        Particles.SetX(I,FSolverVec3(P));Particles.SetP(I,FSolverVec3(P));
        Particles.M(I)=1;Particles.InvM(I)=PinFirstTriangle && I<3?0:1;
    }
    if (!FMath::IsFinite(Relaxation) || Relaxation<=0 || Relaxation>1)
        return TEXT("{\"error\":\"Expected bounded contact relaxation\"}");
    FEmilSurfaceContacts Contact(Rest,{TVec3<int32>(0,1,2),TVec3<int32>(3,4,5)},.02,false,Relaxation,StableOrder);
    Contact.Init(Particles,.01f);
    const int32 Count=Contact.Constraints->GetConstraints().Num();
    for (int32 I=0;I<20;++I) Contact.Apply(Particles,.01f);
    const FVector A(Particles.GetP(0)),B(Particles.GetP(1)),C(Particles.GetP(2));
    const FVector Normal=FVector::CrossProduct(B-A,C-A).GetSafeNormal();
    double MinimumGap=DBL_MAX,FixedError=0;FVector SumDelta(0);
    for (int32 I=0;I<Rest.Num();++I)
    {
        const FVector Delta=FVector(Particles.GetP(I))-FVector(Particles.GetX(I));SumDelta+=Delta;
        if (PinFirstTriangle && I<3) FixedError=FMath::Max(FixedError,Delta.Length());
        if (I>=3 && I<6) MinimumGap=FMath::Min(MinimumGap,FVector::DotProduct(FVector(Particles.GetP(I))-A,Normal));
    }
    const double InteriorError=(Particles.GetP(6)-Particles.GetX(6)).Size();
    return FString::Printf(TEXT("{\"contacts\":%d,\"minimum_gap_cm\":%.12g,\"fixed_point_error_cm\":%.12g,\"sum_displacement_cm\":%.12g,\"interior_movement_cm\":%.12g,\"rigid_first_triangle\":%s,\"relaxation\":%.12g}"),
        Count,MinimumGap,FixedError,SumDelta.Length(),InteriorError,PinFirstTriangle?TEXT("true"):TEXT("false"),Relaxation);
}

FString UEmilNativeChecks::SurfaceOverlapFixture(bool UseGIA,bool ReverseWinding)
{
    using namespace Chaos;using namespace Chaos::Softs;
    const TArray<FVector> Rest={FVector(0,0,0),FVector(1,0,0),FVector(0,1,0),FVector(0,0,1),
        FVector(.25,.25,2),FVector(1.25,.25,2),FVector(.25,1.25,2),FVector(.25,.25,3)};
    FSolverParticles Particles;Particles.AddParticles(Rest.Num());
    for (int32 I=0;I<Rest.Num();++I)
    {
        FVector P=Rest[I];if (I>=4) P.Z-=1.51;
        Particles.SetX(I,FSolverVec3(P));Particles.SetP(I,FSolverVec3(P));
        Particles.M(I)=1;Particles.InvM(I)=I<4?0:1;
    }
    TArray<TVec3<int32>> Faces;
    for (int32 Offset:{0,4})
        for (auto T:TArray<TVec3<int32>>{TVec3<int32>(0,2,1),TVec3<int32>(0,1,3),TVec3<int32>(0,3,2),TVec3<int32>(1,2,3)})
        { for (int32 I=0;I<3;++I) T[I]+=Offset;if (ReverseWinding) Swap(T[1],T[2]);Faces.Add(T); }
    FEmilSurfaceContacts Contact(Rest,MoveTemp(Faces),.02,UseGIA);Contact.Init(Particles,.01f);
    for (int32 I=0;I<30;++I) Contact.Apply(Particles,.01f);
    const FVector Point(Particles.GetP(4));
    const double Outside=FVector::DotProduct(Point-FVector(1,0,0),FVector(1,1,1).GetSafeNormal());
    double FixedError=0;
    for (int32 I=0;I<4;++I) FixedError=FMath::Max(FixedError,double((Particles.GetP(I)-Particles.GetX(I)).Size()));
    double BoundaryVolume=0;
    for (const auto& T:Contact.Mesh.GetElements())
        BoundaryVolume+=double(FVec3::DotProduct(FVec3(Contact.Rest[T[0]]),FVec3::CrossProduct(FVec3(Contact.Rest[T[1]]),FVec3(Contact.Rest[T[2]]))))/6.;
    return FString::Printf(TEXT("{\"gia_requested\":%s,\"gia_active\":%s,\"contacts\":%d,\"signed_outside_gap_cm\":%.12g,\"fixed_point_error_cm\":%.12g,\"point\":[%.12g,%.12g,%.12g],\"reference_boundary_signed_volume\":%.12g}"),
        UseGIA?TEXT("true"):TEXT("false"),Contact.Constraints->GetGlobalIntersectionAnalysis()?TEXT("true"):TEXT("false"),
        Contact.Constraints->GetConstraints().Num(),Outside,FixedError,Point.X,Point.Y,Point.Z,BoundaryVolume);
}
