#include "EmilNativeChecks.h"
#include "EmilMinimumVolume.h"

FString UEmilNativeChecks::MinimumVolumeMeshFixture(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,
    const TArray<int32>& TetIndices,const TArray<double>& InverseMass,int32 ProjectionPasses)
{
    using namespace Chaos;using namespace Chaos::Softs;
    if (Rest.Num()<4 || Rest.Num()>200000 || Rest.Num()!=Deformed.Num() || Rest.Num()!=InverseMass.Num() ||
        TetIndices.Num()%4 || TetIndices.Num()>4000000 || ProjectionPasses<1 || ProjectionPasses>64)
        return TEXT("{\"error\":\"Invalid bounded projection-only mesh fixture\"}");
    FSolverParticles P;P.AddParticles(Rest.Num());
    for (int32 I=0;I<Rest.Num();++I)
    {
        if (Rest[I].ContainsNaN() || Deformed[I].ContainsNaN() || !FMath::IsFinite(InverseMass[I]) || InverseMass[I]<0)
            return TEXT("{\"error\":\"Nonfinite point or invalid inverse mass\"}");
        P.SetX(I,FSolverVec3(Deformed[I]));P.SetP(I,FSolverVec3(Deformed[I]));
        P.InvM(I)=FSolverReal(InverseMass[I]);P.PAndInvM(I).InvM=P.InvM(I);P.M(I)=P.InvM(I)>0?1/P.InvM(I):1;
    }
    TArray<TVec4<int32>> Tets;
    for (int32 I=0;I<TetIndices.Num();I+=4)
    {
        TVec4<int32> T;
        for (int32 J=0;J<4;++J)
        { if (!Rest.IsValidIndex(TetIndices[I+J])) return TEXT("{\"error\":\"Invalid tet index\"}");T[J]=TetIndices[I+J]; }
        if (FMath::Abs(FEmilMinimumVolume::Volume(Rest[T[0]],Rest[T[1]],Rest[T[2]],Rest[T[3]]))<1e-12)
            return TEXT("{\"error\":\"Degenerate reference tet\"}");
        Tets.Add(T);
    }
    FEmilMinimumVolume Floor(P,Rest,Tets,.2,ProjectionPasses);Floor.Init();Floor.Apply(P);
    double FixedError=0,MaximumMove=0;
    for (int32 I=0;I<Rest.Num();++I)
    {
        const double Move=(FVector(P.GetP(I))-Deformed[I]).Length();
        MaximumMove=FMath::Max(MaximumMove,Move);
        if (InverseMass[I]==0) FixedError=FMath::Max(FixedError,Move);
        P.SetX(I,P.GetP(I));
    }
    return FString::Printf(TEXT("{\"fixed_point_error_cm\":%.12g,\"maximum_movement_cm\":%.12g,\"state\":%s}"),
        FixedError,MaximumMove,*Floor.Audit(P));
}
