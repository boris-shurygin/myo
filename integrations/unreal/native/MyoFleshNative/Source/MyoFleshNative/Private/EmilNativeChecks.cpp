#include "EmilNativeChecks.h"
#include "EmilBoneFieldsInternal.h"
#include "EmilMinimumVolume.h"
#include "HAL/IConsoleManager.h"
#include "Modules/ModuleManager.h"
#include "Misc/EngineVersion.h"
#include "Chaos/Deformable/GaussSeidelWeakConstraints.h"
#include "Chaos/Deformable/GaussSeidelNeohookeanConstraints.h"
#include "Chaos/PBDSoftsSolverParticles.h"
#include "Chaos/Convex.h"
#include "ChaosFlesh/ChaosDeformableTetrahedralComponent.h"
#include "ChaosFlesh/ChaosDeformableSolverComponent.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, MyoFleshNative)

namespace
{
using namespace Chaos;
using namespace Chaos::Softs;
TMap<TWeakObjectPtr<UDeformableSolverComponent>,TWeakPtr<FEmilMinimumVolume>> MinimumVolumes;

// Only fixture construction accesses protected data. The calculation below
// calls the installed engine's exported methods, not a copied implementation.
struct FContactFixture : FGaussSeidelSpringConstraints
{
    FContactFixture() : FGaussSeidelSpringConstraints(
        TArray<TArray<int32>>{}, TArray<TArray<FSolverReal>>{}, TArray<FSolverReal>{},
        TArray<TArray<int32>>{}, TArray<TArray<FSolverReal>>{},
        FDeformableXPBDWeightedSpringConstraintParams{}, true, true) {}

    void AddContact(const FSolverReal FirstBary)
    {
        FGaussSeidelSpringConstraintSingleData Contact;
        Contact.SingleIndices = {0, 1, 2};
        Contact.SingleSecondIndices = {3};
        Contact.SingleWeights = {FirstBary, (1-FirstBary)/2, (1-FirstBary)/2};
        Contact.SingleSecondWeights = {1};
        Contact.SingleStiffness = 1000;
        Contact.SingleNormal = FSolverVec3(0, 0, 1);
        Contact.bIsAnisotropic = true;
        Contact.bIsZeroRestLength = true;
        ConstraintsData.AddSingleConstraint(Contact);
    }
};

FString AuditOne(const FSolverReal FirstBary)
{
    FSolverParticles Particles;
    Particles.AddParticles(4);
    const FSolverVec3 Positions[] = {
        FSolverVec3(0,0,0), FSolverVec3(1,0,0), FSolverVec3(0,1,0), FSolverVec3(.2,.3,-.1)};
    for (int32 I=0; I<4; ++I)
    {
        Particles.SetX(I, Positions[I]);
        Particles.SetP(I, Positions[I]);
    }
    FContactFixture Fixture;
    Fixture.ComputeInitialWCData(Particles);
    Fixture.AddContact(FirstBary);
    TArray<TArray<int32>> Constraints, Incident, Local;
    Fixture.ComputeCollisionWCDataSimplified(Constraints, Incident, Local);
    PMatrix<FSolverReal,3,3> H((FSolverReal)0);
    Fixture.AddWCHessian(3, 1, H);
    const auto Residual = [&Fixture, &Particles](FSolverReal Z)
    {
        Particles.SetP(3, FSolverVec3(.2,.3,Z));
        FSolverVec3 R(0);
        PMatrix<FSolverReal,3,3> Unused((FSolverReal)0);
        Fixture.AddWCResidual(Particles, 0, 3, 1, R, Unused);
        return R[2];
    };
    const FSolverReal Epsilon = 1e-4f;
    const FSolverReal Derivative = (Residual(-.1f+Epsilon)-Residual(-.1f-Epsilon))/(2*Epsilon);
    return FString::Printf(TEXT("{\"first_bary\":%.9g,\"native_Hzz\":%.9g,\"native_residual_derivative\":%.9g,\"expected_Hzz\":1000}"),
        (double)FirstBary, (double)H.GetAt(2,2), (double)Derivative);
}
}

FString UEmilNativeChecks::InstallMinimumVolume(UDeformableSolverComponent* Solver,UDeformableTetrahedralComponent* Component,
    const TArray<FVector>& Rest,const TArray<int32>& TetIndices,double MinimumJ,int32 ProjectionPasses)
{
    const auto* ParallelRanges=IConsoleManager::Get().FindConsoleVariable(TEXT("p.Chaos.PBDEvolution.UseNestedParallelFor"));
    if (!ParallelRanges || ParallelRanges->GetInt()!=0)
        return TEXT("{\"error\":\"Shared-particle projection ranges must execute sequentially: set p.Chaos.PBDEvolution.UseNestedParallelFor 0 before FEM\"}");
    if (!IsInGameThread() || !Solver || !Component || Solver->IsComponentTickEnabled() || Solver->SolverTiming.bDoThreadedAdvance ||
        Rest.Num()<4 || Rest.Num()>200000 || TetIndices.Num()%4 || TetIndices.Num()>4000000 || MinimumJ<=0 || MinimumJ>=1 || ProjectionPasses<1 || ProjectionPasses>64)
        return TEXT("{\"error\":\"Invalid bounded synchronous volume-constraint input\"}");
    auto Access=Solver->PhysicsThreadAccess();
    if (!Access() || !Access.GetEvolution() || !Access.GetProperties().bDoQuasistatics)
        return TEXT("{\"error\":\"Expected initialized quasistatic native solver\"}");
    if (MinimumVolumes.FindRef(Solver).IsValid()) return TEXT("{\"error\":\"Minimum volume already installed\"}");
    auto* Evolution=Access.GetEvolution();const auto& Particles=Evolution->Particles();
    if (int32(Particles.Size())!=Rest.Num()) return TEXT("{\"error\":\"This fixture requires one contiguous owned tissue range\"}");
    for (int32 I=0;I<Rest.Num();++I) if (Access.GetObjectsMap()[I]!=Component || Rest[I].ContainsNaN())
        return TEXT("{\"error\":\"Unexpected tissue owner or invalid rest point\"}");
    TArray<Chaos::TVec4<int32>> Tets;
    for (int32 I=0;I<TetIndices.Num();I+=4)
    {
        Chaos::TVec4<int32> T;
        for (int32 J=0;J<4;++J)
        {
            if (!Rest.IsValidIndex(TetIndices[I+J])) return TEXT("{\"error\":\"Invalid native tetrahedron index\"}");
            T[J]=TetIndices[I+J];
        }
        if (FMath::Abs(FEmilMinimumVolume::Volume(Rest[T[0]],Rest[T[1]],Rest[T[2]],Rest[T[3]]))<1e-12)
            return TEXT("{\"error\":\"Degenerate reference tetrahedron\"}");
        Tets.Add(T);
    }
    auto Constraint=MakeShared<FEmilMinimumVolume>(Particles,Rest,Tets,MinimumJ,ProjectionPasses);
    const int32 Init=Evolution->AddConstraintInitRange(1,true);
    Evolution->ConstraintInits()[Init]=[Constraint](auto&,auto){Constraint->Init();};
    const int32 Rule=Evolution->AddPostCollisionConstraintRuleRange(1,true);
    Evolution->PostCollisionConstraintRules()[Rule]=[Constraint](auto& P,auto){Constraint->Apply(P);};
    MinimumVolumes.Add(Solver,Constraint);
    return Constraint->Audit(Particles);
}

FString UEmilNativeChecks::MinimumVolumeState(UDeformableSolverComponent* Solver)
{
    if (!IsInGameThread() || !Solver || Solver->IsComponentTickEnabled() || Solver->SolverTiming.bDoThreadedAdvance) return TEXT("{\"error\":\"Pause synchronous solver before state readback\"}");
    auto Constraint=MinimumVolumes.FindRef(Solver).Pin();auto Access=Solver->PhysicsThreadAccess();
    if (!Constraint || !Access() || !Access.GetEvolution()) return TEXT("{\"error\":\"No owned volume constraint\"}");
    return Constraint->Audit(Access.GetEvolution()->Particles());
}

FString UEmilNativeChecks::MinimumVolumeFixture(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,int32 FreeLocalIndex,double MinimumJ)
{
    using namespace Chaos::Softs;
    if (Rest.Num()!=4 || Deformed.Num()!=4 || FreeLocalIndex<0 || FreeLocalIndex>3 || MinimumJ<=0 || MinimumJ>=1)
        return TEXT("{\"error\":\"Invalid single-cell volume fixture\"}");
    FSolverParticles Particles;Particles.AddParticles(4);
    for (int32 I=0;I<4;++I)
    {
        Particles.SetX(I,FSolverVec3(Rest[I]));Particles.SetP(I,FSolverVec3(Deformed[I]));
        Particles.M(I)=1;Particles.InvM(I)=I==FreeLocalIndex?1:0;
    }
    FEmilMinimumVolume Constraint(Particles,Rest,{Chaos::TVec4<int32>(0,1,2,3)},MinimumJ);
    Constraint.Init();Constraint.Apply(Particles);
    double FixedError=0,Move=0;
    for (int32 I=0;I<4;++I)
    {
        const double Difference=(FVector(Particles.GetP(I))-Deformed[I]).Length();
        if (I==FreeLocalIndex) Move=Difference;else FixedError=FMath::Max(FixedError,Difference);
        Particles.SetX(I,Particles.GetP(I));
    }
    return FString::Printf(TEXT("{\"fixed_point_error_cm\":%.12g,\"free_movement_cm\":%.12g,\"state\":%s}"),FixedError,Move,*Constraint.Audit(Particles));
}

FString UEmilNativeChecks::ContactHessianAudit()
{
    return FString::Printf(TEXT("{\"engine\":\"%s\",\"native_fixture\":true,\"rows\":[%s,%s]}"),
        *FEngineVersion::Current().ToString(), *AuditOne(.5f), *AuditOne(0.f));
}

FString UEmilNativeChecks::ElasticTetAudit(const TArray<FVector>& Rest, const TArray<FVector>& Deformed, int32 FreeLocalIndex)
{
    using namespace Chaos;using namespace Chaos::Softs;
    if (!IsInGameThread() || Rest.Num()!=4 || Deformed.Num()!=4 || FreeLocalIndex<0 || FreeLocalIndex>3)
        return TEXT("{\"error\":\"Expected one bounded elastic tet fixture\"}");
    FSolverParticles Particles;Particles.AddParticles(4);
    const FVector Origin=Rest[0];
    for (int32 I=0;I<4;++I)
    {
        Particles.SetX(I,FSolverVec3(Rest[I]-Origin));Particles.SetP(I,Particles.GetX(I));
        Particles.M(I)=1;Particles.InvM(I)=I==FreeLocalIndex?1:0;
    }
    TArray<TArray<int32>> Incident,Local;
    for (int32 I=0;I<4;++I) { Incident.Add({0});Local.Add({I}); }
    FGaussSeidelNeohookeanTetrahedralConstraints Elastic(Particles,{TVec4<int32>(0,1,2,3)},
        {100000.f},{.49f},TArray<FSolverReal>{1.f},MoveTemp(Incident),MoveTemp(Local),0,4,true,false);
    for (int32 I=0;I<4;++I) Particles.SetP(I,FSolverVec3(Deformed[I]-Origin));
    FSolverParticlesRange Range(&Particles,0,4);
    const auto Evaluate=[&](PMatrix<FSolverReal,3,3>& H)
    {
        FSolverVec3 R(0);Elastic.AddHyperelasticResidualAndHessian(Range,0,FreeLocalIndex,.01f,R,H);return R;
    };
    PMatrix<FSolverReal,3,3> H((FSolverReal)0);const auto R=Evaluate(H);
    const auto Position=Particles.GetP(FreeLocalIndex);
    FString Matrix=TEXT("["),Derivative=TEXT("[");
    double MaxDifference=0,MaxReference=0;
    for (int32 Axis=0;Axis<3;++Axis)
    {
        auto Plus=Position,Minus=Position;Plus[Axis]+=.0001f;Minus[Axis]-=.0001f;
        PMatrix<FSolverReal,3,3> Unused0((FSolverReal)0),Unused1((FSolverReal)0);
        Particles.SetP(FreeLocalIndex,Plus);const auto RP=Evaluate(Unused0);
        Particles.SetP(FreeLocalIndex,Minus);const auto RM=Evaluate(Unused1);
        const auto D=(RP-RM)/.0002f;
        if (Axis) { Matrix+=TEXT(",");Derivative+=TEXT(","); }
        Matrix+=TEXT("[");Derivative+=TEXT("[");
        for (int32 Row=0;Row<3;++Row)
        {
            if (Row) { Matrix+=TEXT(",");Derivative+=TEXT(","); }
            Matrix+=FString::Printf(TEXT("%.12g"),double(H.GetAt(Row,Axis)));
            Derivative+=FString::Printf(TEXT("%.12g"),double(D[Row]));
            MaxDifference=FMath::Max(MaxDifference,FMath::Abs(double(H.GetAt(Row,Axis))-D[Row]));
            MaxReference=FMath::Max(MaxReference,FMath::Abs(double(D[Row])));
        }
        Matrix+=TEXT("]");Derivative+=TEXT("]");
    }
    return FString::Printf(TEXT("{\"native_elastic_fixture\":true,\"young\":100000,\"poisson\":0.49,\"dt\":0.01,\"free_local_index\":%d,\"native_residual\":[%.12g,%.12g,%.12g],\"native_hessian_columns\":%s],\"residual_derivative_columns\":%s],\"maximum_relative_error\":%.12g}"),
        FreeLocalIndex,double(R.X),double(R.Y),double(R.Z),*Matrix,*Derivative,MaxDifference/FMath::Max(MaxReference,1e-12));
}

FString UEmilNativeChecks::ConvexPlaneAudit(const TArray<FVector>& Vertices, const TArray<FVector>& Queries, int32 BuildMethod)
{
    if (!IsInGameThread() || Vertices.Num()<4 || Vertices.Num()>10000 || Queries.Num()>20000 || BuildMethod<0 || BuildMethod>3)
    {
        return TEXT("{\"error\":\"Invalid bounded native convex fixture input\"}");
    }
    TArray<Chaos::FConvex::FVec3Type> Input;
    for (const FVector& V : Vertices) Input.Emplace(V);
    const Chaos::FConvex Hull(Input, 0., static_cast<Chaos::FConvexBuilder::EBuildMethod>(BuildMethod));
    FString Result=FString::Printf(TEXT("{\"native_constructor\":true,\"build_method\":%d,\"vertices\":%d,\"planes\":["),BuildMethod,Hull.NumVertices());
    for (int32 I=0; I<Hull.NumPlanes(); ++I)
    {
        const auto& P=Hull.GetPlane(I);
        const auto X=P.X(); const auto N=P.Normal();
        if (I) Result+=TEXT(",");
        Result+=FString::Printf(TEXT("[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]"),
            double(X.X),double(X.Y),double(X.Z),double(N.X),double(N.Y),double(N.Z));
    }
    Result+=TEXT("],\"query_phi\":[");
    for (int32 I=0; I<Queries.Num(); ++I)
    {
        Chaos::FVec3 Normal;
        const double Phi=Hull.PhiWithNormal(Chaos::FVec3(Queries[I]),Normal);
        if (I) Result+=TEXT(",");
        Result+=FString::Printf(TEXT("%.12g"),Phi);
    }
    return Result+TEXT("]}");
}

TArray<FVector> UEmilNativeChecks::SolverPositions(UDeformableSolverComponent* Solver, UDeformableTetrahedralComponent* Component)
{
    TArray<FVector> Result;
    if (!IsInGameThread() || !Solver || !Component || Solver->IsComponentTickEnabled()) return Result;
    auto Access=Solver->PhysicsThreadAccess();
    if (!Access() || !Access.GetEvolution()) return Result;
    const auto& Particles=Access.GetEvolution()->Particles();
    const auto& Owners=Access.GetObjectsMap();
    for (int32 I=0; I<int32(Particles.Size()); ++I)
        if (Owners[I]==Component) Result.Add(FVector(Particles.GetX(I)));
    return Result;
}

FString UEmilNativeChecks::BoneFieldAudit(const TArray<FVector>& Vertices, const TArray<int32>& Triangles,
    const FTransform& GridToSource, double SpacingCm, const TArray<FVector>& Queries)
{
    if (!IsInGameThread() || Queries.Num()>30000) return TEXT("{\"error\":\"Invalid bounded bone field audit\"}");
    FString Error;
    auto Field=BuildEmilBoneField(Vertices,Triangles,GridToSource,SpacingCm,Error);
    if (!Field) return FString::Printf(TEXT("{\"error\":\"%s\"}"),*Error);
    const auto Counts=Field->GetGrid().Counts();const auto Dx=Field->GetGrid().Dx();
    FString Result=FString::Printf(TEXT("{\"native_level_set\":true,\"counts\":[%d,%d,%d],\"dx_cm\":[%.12g,%.12g,%.12g],\"query_phi\":["),
        Counts.X,Counts.Y,Counts.Z,Dx.X,Dx.Y,Dx.Z);
    for (int32 I=0;I<Queries.Num();++I)
    {
        Chaos::FVec3 Normal;
        const double Phi=Field->PhiWithNormal(Chaos::FVec3(GridToSource.InverseTransformPosition(Queries[I])),Normal);
        if (I) Result+=TEXT(",");
        Result+=FString::Printf(TEXT("%.12g"),Phi);
    }
    return Result+TEXT("]}");
}

FString UEmilNativeChecks::LiveCollisionAudit(UDeformableSolverComponent* Solver, const TArray<FVector>& Queries)
{
    if (!IsInGameThread() || !Solver || Solver->IsComponentTickEnabled() || Queries.Num()>20000)
        return TEXT("{\"error\":\"Disable synchronous solver tick after readback before querying collision data\"}");
    auto Access=Solver->PhysicsThreadAccess();
    if (!Access() || !Access.GetEvolution()) return TEXT("{\"error\":\"No native evolution\"}");
    auto* Evolution=Access.GetEvolution();
    FString Result=TEXT("{\"live_native_shapes\":true,\"shapes\":[");
    int32 Count=0;
    Evolution->CollisionParticlesActiveView().SequentialFor([&](auto& Particles,int32 I)
    {
        const auto& Geometry=Particles.GetGeometry(I);
        if (!Geometry) return;
        const FTransform Frame(FQuat(Particles.GetR(I)),FVector(Particles.GetX(I)));
        const FVector X=Frame.GetLocation(); const FQuat Q=Frame.GetRotation();
        if (Count++) Result+=TEXT(",");
        Result+=FString::Printf(TEXT("{\"index\":%d,\"type\":%d,\"position\":[%.12g,%.12g,%.12g],\"rotation\":[%.12g,%.12g,%.12g,%.12g],\"query_phi\":["),
            I,int32(Geometry->GetType()),X.X,X.Y,X.Z,Q.X,Q.Y,Q.Z,Q.W);
        for (int32 J=0; J<Queries.Num(); ++J)
        {
            Chaos::FVec3 Normal;
            const double Phi=Geometry->PhiWithNormal(Chaos::FVec3(Frame.InverseTransformPosition(Queries[J])),Normal);
            if (J) Result+=TEXT(",");
            Result+=FString::Printf(TEXT("%.12g"),Phi);
        }
        Result+=TEXT("]}");
    });
    return Result+TEXT("]}");
}
