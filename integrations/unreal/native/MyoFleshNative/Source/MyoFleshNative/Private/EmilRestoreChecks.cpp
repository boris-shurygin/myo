#include "EmilNativeChecks.h"
#include "Chaos/PBDSoftsSolverParticles.h"
#include "ChaosFlesh/ChaosDeformableTetrahedralComponent.h"
#include "ChaosFlesh/ChaosDeformableSolverComponent.h"

FString UEmilNativeChecks::RestoreQuasistaticPositions(UDeformableSolverComponent* Solver,
    UDeformableTetrahedralComponent* Component,const TArray<FVector>& Positions)
{
    using namespace Chaos::Softs;
    if (!IsInGameThread() || !Solver || !Component || Solver->IsComponentTickEnabled() ||
        Solver->SolverTiming.bDoThreadedAdvance || Positions.Num()<4 || Positions.Num()>200000)
        return TEXT("{\"error\":\"Pause an owned synchronous solver before restoring a quasistatic diagnostic\"}");
    auto Access=Solver->PhysicsThreadAccess();
    if (!Access() || !Access.GetEvolution() || !Access.GetProperties().bDoQuasistatics)
        return TEXT("{\"error\":\"Expected initialized quasistatic evolution\"}");
    auto& P=Access.GetEvolution()->Particles();const auto& Owners=Access.GetObjectsMap();
    if (int32(P.Size())!=Positions.Num()) return TEXT("{\"error\":\"Expected one complete owned particle range\"}");
    double HardError=0,MaximumChange=0;int32 Hard=0;
    // Validate the ENTIRE input before any mutation. A snapshot from another
    // pose cannot silently move the current kinematic boundary.
    for (int32 I=0;I<Positions.Num();++I)
    {
        if (Owners[I]!=Component || Positions[I].ContainsNaN() || Positions[I].GetAbsMax()>=1000)
            return TEXT("{\"error\":\"Invalid owner or bounded source positions\"}");
        const double Error=(FVector(P.GetX(I))-Positions[I]).Length();
        MaximumChange=FMath::Max(MaximumChange,Error);
        if (P.InvM(I)==0) {++Hard;HardError=FMath::Max(HardError,Error);}
    }
    if (HardError>.0005) return TEXT("{\"error\":\"Saved positions disagree with the current hard bone boundary\"}");
    double ReadbackError=0;
    for (int32 I=0;I<Positions.Num();++I)
    {
        const FSolverVec3 X(Positions[I]);
        P.SetX(I,X);P.SetP(I,X);P.SetV(I,FSolverVec3(0));P.VPrev(I)=FSolverVec3(0);
        ReadbackError=FMath::Max(ReadbackError,(FVector(P.GetX(I))-Positions[I]).Length());
    }
    return FString::Printf(TEXT("{\"particles\":%d,\"hard_particles\":%d,\"hard_input_error_cm\":%.12g,\"maximum_change_cm\":%.12g,\"readback_error_cm\":%.12g,\"velocities_reset\":true,\"rest_data_changed\":false,\"scope\":\"Quasistatic diagnostic restart only; native next-entry equivalence must be checked\"}"),
        Positions.Num(),Hard,HardError,MaximumChange,ReadbackError);
}
