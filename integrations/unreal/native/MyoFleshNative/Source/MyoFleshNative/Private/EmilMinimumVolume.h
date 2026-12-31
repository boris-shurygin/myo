#pragma once

#include "CoreMinimal.h"
#include "Chaos/PBDSoftsSolverParticles.h"
#include "Chaos/GraphColoring.h"
#include "Chaos/Framework/Parallel.h"
#include "EmilContactTrace.h"

/** Mass-weighted XPBD unilateral signed-volume constraint, zero compliance.
 * This runs inside Chaos evolution, never on a rendered mesh or source asset.
 */
class FEmilMinimumVolume
{
public:
    using FParticles=Chaos::Softs::FSolverParticles;
    TArray<Chaos::TVec4<int32>> Tets;
    TArray<double> RestVolume,Sign,Lambda;
    TArray<TArray<int32>> Colors;
    double MinimumJ;
    int32 ProjectionPasses,LastPasses=0;
    TArray<uint8> Changed;
    FString TracePrefix;
    int32 ApplyCalls=0;

    FEmilMinimumVolume(const FParticles& Particles,const TArray<FVector>& Rest,
        const TArray<Chaos::TVec4<int32>>& InTets,double InMinimumJ,int32 InPasses=1)
        :Tets(InTets),MinimumJ(InMinimumJ),ProjectionPasses(InPasses)
    {
        TracePrefix=EmilContactTracePrefix();
        for (const auto& Tet:Tets)
        {
            const double V=Volume(Rest[Tet[0]],Rest[Tet[1]],Rest[Tet[2]],Rest[Tet[3]]);
            RestVolume.Add(FMath::Abs(V));Sign.Add(V>=0?1.:-1.);
        }
        Lambda.Init(0.,Tets.Num());
        Changed.Init(0,Tets.Num());
        Colors=Chaos::FGraphColoring::ComputeGraphColoring(Tets,Particles);
    }

    static double Volume(const FVector3d& A,const FVector3d& B,const FVector3d& C,const FVector3d& D)
    { return FVector3d::DotProduct(FVector3d::CrossProduct(B-A,C-A),D-A)/6.; }

    void Init() { for (double& L:Lambda) L=0; }

    bool ApplyOne(FParticles& Particles,int32 Index)
    {
        const auto& T=Tets[Index];
        const FVector3d A(Particles.GetP(T[0])),B(Particles.GetP(T[1])),C(Particles.GetP(T[2])),D(Particles.GetP(T[3]));
        const double Constraint=Sign[Index]*Volume(A,B,C,D)-MinimumJ*RestVolume[Index];
        if (Constraint>=0 && Lambda[Index]<=0) return false;
        FVector3d Gradient[4];
        Gradient[1]=FVector3d::CrossProduct(C-A,D-A)*(Sign[Index]/6.);
        Gradient[2]=FVector3d::CrossProduct(D-A,B-A)*(Sign[Index]/6.);
        Gradient[3]=FVector3d::CrossProduct(B-A,C-A)*(Sign[Index]/6.);
        Gradient[0]=-Gradient[1]-Gradient[2]-Gradient[3];
        double Denominator=0;
        for (int32 I=0;I<4;++I) Denominator+=Particles.InvM(T[I])*Gradient[I].SquaredLength();
        if (Denominator<1e-24) return false;
        const double Next=FMath::Max(0.,Lambda[Index]-Constraint/Denominator);
        const double Delta=Next-Lambda[Index];Lambda[Index]=Next;
        bool Moved=false;
        for (int32 I=0;I<4;++I) if (Particles.InvM(T[I])>0)
        {
            const auto Before=Particles.GetP(T[I]);
            const auto After=Before+Chaos::Softs::FSolverVec3(Gradient[I]*(Particles.InvM(T[I])*Delta));
            Moved|=Before!=After;Particles.SetP(T[I],After);
        }
        return Moved;
    }

    void Apply(FParticles& Particles)
    {
        ++ApplyCalls;
        SaveEmilContactTrace(Particles,TracePrefix,TEXT("-floor-input"),ApplyCalls);
        CheckEmilContactBounds(Particles,TEXT("before minimum-volume projection"));
        LastPasses=0;
        for (int32 Pass=0;Pass<ProjectionPasses;++Pass)
        {
            for (const auto& Color:Colors)
                Chaos::PhysicsParallelFor(Color.Num(),[&](int32 I){Changed[Color[I]]=ApplyOne(Particles,Color[I]);});
            ++LastPasses;
            bool Any=false;for (uint8 Value:Changed) Any|=Value!=0;
            if (!Any) break;
        }
        SaveEmilContactTrace(Particles,TracePrefix,TEXT("-floor"),ApplyCalls);
        CheckEmilContactBounds(Particles,TEXT("after minimum-volume projection"));
    }

    FString Audit(const FParticles& Particles) const
    {
        double Minimum=DBL_MAX,MaximumLambda=0;int32 Active=0,Below=0;
        for (int32 I=0;I<Tets.Num();++I)
        {
            const auto& T=Tets[I];
            const double J=Sign[I]*Volume(FVector3d(Particles.GetX(T[0])),FVector3d(Particles.GetX(T[1])),
                FVector3d(Particles.GetX(T[2])),FVector3d(Particles.GetX(T[3])))/RestVolume[I];
            Minimum=FMath::Min(Minimum,J);Below+=J<MinimumJ-1e-4;
            Active+=Lambda[I]>1e-12;MaximumLambda=FMath::Max(MaximumLambda,Lambda[I]);
        }
        return FString::Printf(TEXT("{\"constraints\":%d,\"minimum_J_setting\":%.12g,\"minimum_current_J\":%.12g,\"below_floor\":%d,\"active_unilateral_constraints\":%d,\"maximum_solver_lambda\":%.12g,\"projection_pass_limit\":%d,\"last_projection_passes\":%d}"),
            Tets.Num(),MinimumJ,Minimum,Below,Active,MaximumLambda,ProjectionPasses,LastPasses);
    }
};
