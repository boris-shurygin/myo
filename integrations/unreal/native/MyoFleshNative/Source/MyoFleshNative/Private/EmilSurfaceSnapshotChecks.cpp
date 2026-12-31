#include "EmilNativeChecks.h"
#include "EmilSurfaceContacts.h"

static FString RunSurfaceSnapshot(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,
    const TArray<int32>& Triangles,const TArray<double>& InverseMass,bool StableOrder,int32 ProjectionPasses,bool DirectionDetails,
    const TArray<int32>* VertexGeometry,const TArray<FVector>* Predicted=nullptr)
{
    using namespace Chaos;using namespace Chaos::Softs;
    if (Rest.Num()<4 || Rest.Num()>200000 || Deformed.Num()!=Rest.Num() || InverseMass.Num()!=Rest.Num() ||
        !Triangles.Num() || Triangles.Num()%3 || Triangles.Num()>3000000 || ProjectionPasses<1 || ProjectionPasses>64 ||
        (Predicted && Predicted->Num()!=Rest.Num()))
        return TEXT("{\"error\":\"Invalid bounded contact-only snapshot\"}");
    FSolverParticles P;P.AddParticles(Rest.Num());
    for (int32 I=0;I<Rest.Num();++I)
    {
        if (Rest[I].ContainsNaN() || Deformed[I].ContainsNaN() || (Predicted && (*Predicted)[I].ContainsNaN()) ||
            !FMath::IsFinite(InverseMass[I]) || InverseMass[I]<0)
            return TEXT("{\"error\":\"Nonfinite point or invalid inverse mass\"}");
        P.SetX(I,FSolverVec3(Deformed[I]));P.SetP(I,FSolverVec3(Predicted?(*Predicted)[I]:Deformed[I]));
        P.InvM(I)=FSolverReal(InverseMass[I]);P.PAndInvM(I).InvM=P.InvM(I);P.M(I)=P.InvM(I)>0?1/P.InvM(I):1;
    }
    TArray<TVec3<int32>> Faces;
    for (int32 I=0;I<Triangles.Num();I+=3)
    {
        TVec3<int32> T;
        for (int32 J=0;J<3;++J)
        { if (!Rest.IsValidIndex(Triangles[I+J])) return TEXT("{\"error\":\"Invalid face index\"}");T[J]=Triangles[I+J]; }
        if (FVector::CrossProduct(Rest[T[1]]-Rest[T[0]],Rest[T[2]]-Rest[T[0]]).SquaredLength()<1e-20)
            return TEXT("{\"error\":\"Degenerate reference face\"}");
        Faces.Add(T);
    }
    FEmilSurfaceContacts Contact(Rest,MoveTemp(Faces),.02,true,1.,StableOrder,ProjectionPasses);
    if (VertexGeometry && !Contact.ConfigureVolumeInterContacts(*VertexGeometry))
        return TEXT("{\"error\":\"Invalid closed-volume geometry labels\"}");
    Contact.Init(P,.01f);const FString Before=Contact.Audit(P,true);
    TArray<FString> InwardRows,DirectionRows,SelfRows;int32 InwardCount=0,DirectionCount=0,SelfCount=0;
    if (DirectionDetails)
    {
        TArray<int32> Parent;for (int32 I=0;I<Contact.Rest.Num();++I) Parent.Add(I);
        auto Root=[&Parent](int32 I)
        { while (Parent[I]!=I) { Parent[I]=Parent[Parent[I]];I=Parent[I]; } return I; };
        for (const auto& T:Contact.Mesh.GetElements())
            for (int32 J=1;J<3;++J) Parent[Root(T[J])]=Root(T[0]);
        TMap<int32,double> Volumes;
        for (const auto& T:Contact.Mesh.GetElements())
            Volumes.FindOrAdd(Root(T[0]))+=double(FVec3::DotProduct(FVec3(Contact.Rest[T[0]]),
                FVec3::CrossProduct(FVec3(Contact.Rest[T[1]]),FVec3(Contact.Rest[T[2]]))))/6.;
        const auto& Pairs=Contact.Pairs();
        const auto& Barys=Contact.Barys();
        for (int32 I=0;I<Pairs.Num();++I)
        {
            const auto& T=Pairs[I];
            const bool Self=Contact.Geometry.Num()?Contact.Geometry[T[0]]==Contact.Geometry[T[1]]:Root(T[0])==Root(T[1]);
            const bool OutwardFlip=Contact.Geometry.Num()?Contact.OutwardSign.FindChecked(Contact.Geometry[T[1]])<0:Volumes[Root(T[1])]<0;
            const bool WrongNormal=Contact.EffectiveFlip(I)!=OutwardFlip;
            const FSolverVec3 Delta=Contact.ContactDelta(Contact.SurfaceParticles,I);
            if (Delta.SizeSquared()<1e-16f) continue;
            if (Self) ++SelfCount;
            else {++DirectionCount;if (WrongNormal) ++InwardCount;}
            if ((Self?SelfRows.Num():DirectionRows.Num())>=2000) continue;
            const auto& B=Barys[I];
            const FString Row=FString::Printf(TEXT("{\"particles\":[%d,%d,%d,%d],\"inverse_mass\":[%.12g,%.12g,%.12g,%.12g],\"bary\":[%.12g,%.12g,%.12g],\"native_delta\":[%.12g,%.12g,%.12g],\"normal_flipped\":%s}"),
                Contact.SurfaceToFull[T[0]],Contact.SurfaceToFull[T[1]],Contact.SurfaceToFull[T[2]],Contact.SurfaceToFull[T[3]],
                double(Contact.SurfaceParticles.InvM(T[0])),double(Contact.SurfaceParticles.InvM(T[1])),
                double(Contact.SurfaceParticles.InvM(T[2])),double(Contact.SurfaceParticles.InvM(T[3])),
                double(B[0]),double(B[1]),double(B[2]),double(Delta[0]),double(Delta[1]),double(Delta[2]),Contact.EffectiveFlip(I)?TEXT("true"):TEXT("false"));
            if (Self) SelfRows.Add(Row);
            else {DirectionRows.Add(Row);if (WrongNormal) InwardRows.Add(Row);}
        }
    }
    Contact.Apply(P,.01f);
    Contact.SaveContactInput(P,TEXT("-snapshot"));
    double FixedError=0,MaximumMove=0;
    for (int32 I=0;I<Rest.Num();++I)
    {
        const double Move=(FVector(P.GetP(I))-(Predicted?(*Predicted)[I]:Deformed[I])).Length();
        MaximumMove=FMath::Max(MaximumMove,Move);
        if (InverseMass[I]==0) FixedError=FMath::Max(FixedError,Move);
        P.SetX(I,P.GetP(I));
    }
    return FString::Printf(TEXT("{\"fixed_point_error_cm\":%.12g,\"maximum_movement_cm\":%.12g,\"before\":%s,\"after\":%s,\"active_inward_inter_pairs\":%d,\"inward_pairs\":[%s],\"active_inter_pairs\":%d,\"direction_pairs\":[%s],\"active_self_pairs\":%d,\"self_direction_pairs\":[%s]}"),
        FixedError,MaximumMove,*Before,*Contact.Audit(P),InwardCount,*FString::Join(InwardRows,TEXT(",")),DirectionCount,*FString::Join(DirectionRows,TEXT(",")),SelfCount,*FString::Join(SelfRows,TEXT(",")));
}

FString UEmilNativeChecks::SurfaceSnapshotFixture(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,
    const TArray<int32>& Triangles,const TArray<double>& InverseMass,bool StableOrder,int32 ProjectionPasses,bool DirectionDetails)
{ return RunSurfaceSnapshot(Rest,Deformed,Triangles,InverseMass,StableOrder,ProjectionPasses,DirectionDetails,nullptr); }

FString UEmilNativeChecks::VolumeSurfaceSnapshotFixture(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,
    const TArray<int32>& Triangles,const TArray<double>& InverseMass,const TArray<int32>& VertexGeometry,bool StableOrder,int32 ProjectionPasses)
{ return RunSurfaceSnapshot(Rest,Deformed,Triangles,InverseMass,StableOrder,ProjectionPasses,true,&VertexGeometry); }

FString UEmilNativeChecks::VolumePredictionSnapshotFixture(const TArray<FVector>& Rest,const TArray<FVector>& Positions,
    const TArray<FVector>& Predicted,const TArray<int32>& Triangles,const TArray<double>& InverseMass,
    const TArray<int32>& VertexGeometry)
{ return RunSurfaceSnapshot(Rest,Positions,Triangles,InverseMass,false,1,true,&VertexGeometry,&Predicted); }
