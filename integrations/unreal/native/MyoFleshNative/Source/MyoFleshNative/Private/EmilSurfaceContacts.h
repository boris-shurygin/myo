#pragma once

#include "CoreMinimal.h"
#include "Chaos/PBDCollisionSpringConstraints.h"
#include "Chaos/Triangle.h"
#include "EmilSolidContacts.h"
#include "EmilContactTrace.h"

/** Native Chaos PBD surface contact, separate from the GS spring-Hessian path.
 * Use the complete submesh so rigid endpoint faces retain their real indices.
 * No deformation, source edits or pose-specific particle lists are baked here.
 */
class FEmilSurfaceContacts
{
public:
    using FParticles=Chaos::Softs::FSolverParticles;
    using FReal=Chaos::Softs::FSolverReal;
    using FVec=Chaos::Softs::FSolverVec3;
    Chaos::FTriangleMesh Mesh;
    TArray<FVec> Rest;
    TArray<int32> SurfaceToFull;
    FParticles SurfaceParticles;
    TUniquePtr<Chaos::Softs::FPBDCollisionSpringConstraints> Constraints;
    TUniquePtr<Chaos::Softs::FPBDTriangleMeshCollisions> Intersections;
    Chaos::FTriangleMesh::TSpatialHashType<FReal> Spatial;
    double Thickness;
    double RelaxationSetting;
    bool bGIA;
    bool bStableOrder;
    int32 ProjectionPasses;
    TArray<int32> ConstraintOrder;
    int32 FullParticleCount;
    TArray<int32> Geometry;
    TMap<int32,double> OutwardSign;
    TArray<Chaos::TVec4<int32>> VolumePairs;
    TArray<FVec> VolumeBarys,VolumeNormals;
    TArray<int32> NativePairIndices;
    double LastSolidSearchMs=0.,TotalSolidSearchMs=0.;
    int32 SolidSearchCalls=0;
    int32 InitCalls=0;
    FString TraceInputPrefix;

    void SaveContactInput(const FParticles& Particles,const TCHAR* Stage=TEXT("")) const
    {
        if (TraceInputPrefix.IsEmpty()) return;
        checkf(int32(Particles.Size())==FullParticleCount,TEXT("Unexpected traced contact particle owner"));
        SaveEmilContactTrace(Particles,TraceInputPrefix,Stage,InitCalls);
    }

    void TraceSolidStage(const TCHAR* Stage) const
    {
        if (Geometry.Num()) UE_LOG(LogTemp,Display,TEXT("MyoSolidContact init%d %s"),InitCalls,Stage);
    }

    const TArray<Chaos::TVec4<int32>>& Pairs() const
    { return Geometry.Num()?VolumePairs:Constraints->GetConstraints(); }
    const TArray<FVec>& Barys() const
    { return Geometry.Num()?VolumeBarys:Constraints->GetBarys(); }

    void RebuildConstraintOrder()
    {
        ConstraintOrder.Reset();
        if (!bStableOrder) return;
        const auto& CurrentPairs=Pairs();
        for (int32 I=0;I<CurrentPairs.Num();++I) ConstraintOrder.Add(I);
        ConstraintOrder.Sort([&CurrentPairs](int32 A,int32 B)
        {
            for (int32 J=0;J<4;++J)
                if (CurrentPairs[A][J]!=CurrentPairs[B][J]) return CurrentPairs[A][J]<CurrentPairs[B][J];
            return A<B;
        });
    }

    void RefreshVolumePairs()
    {
        if (!Geometry.Num()) return;
        VolumePairs.Reset();VolumeBarys.Reset();VolumeNormals.Reset();NativePairIndices.Reset();
        const auto& NativePairs=Constraints->GetConstraints();
        for (int32 I=0;I<NativePairs.Num();++I)
        {
            const auto& T=NativePairs[I];
            // Cloth's two-sided law remains solely for self-contact. Inter
            // contact is detected independently against whole closed solids.
            if (Geometry[T[0]]!=Geometry[T[1]]) continue;
            VolumePairs.Add(T);VolumeBarys.Add(Constraints->GetBarys()[I]);
            VolumeNormals.Add(FVec(0));NativePairIndices.Add(I);
        }
        TArray<FEmilSolidPair> Solid;
        const double SearchStart=FPlatformTime::Seconds();
        checkf(BuildEmilSolidPairs(SurfaceParticles,Mesh.GetElements(),Geometry,OutwardSign,2*Thickness,Solid),
            TEXT("Closed-volume contact requires valid closed manifold boundaries"));
        LastSolidSearchMs=(FPlatformTime::Seconds()-SearchStart)*1000.;
        TotalSolidSearchMs+=LastSolidSearchMs;++SolidSearchCalls;
        for (const auto& Pair:Solid)
        {
            VolumePairs.Add(Pair.Particles);VolumeBarys.Add(Pair.Bary);
            VolumeNormals.Add(Pair.Normal);NativePairIndices.Add(INDEX_NONE);
        }
    }

    FEmilSurfaceContacts(const TArray<FVector>& InRest,TArray<Chaos::TVec3<int32>>&& Faces,double InThickness,bool UseGIA=false,double Relaxation=1.,bool StableOrder=false,int32 InPasses=1)
        :Thickness(InThickness),RelaxationSetting(Relaxation),bGIA(UseGIA),bStableOrder(StableOrder),ProjectionPasses(InPasses),FullParticleCount(InRest.Num())
    {
        // Cloth's legacy Init visits its entire particle range. Compact only
        // actual volume-boundary vertices so interior FEM particles cannot
        // accidentally become self-contact query points.
        TSet<int32> FullSurface;
        for (const auto& T:Faces) for (int32 I=0;I<3;++I) FullSurface.Add(T[I]);
        SurfaceToFull=FullSurface.Array();SurfaceToFull.Sort();
        TArray<int32> FullToSurface;FullToSurface.Init(INDEX_NONE,InRest.Num());
        for (int32 I=0;I<SurfaceToFull.Num();++I)
        { FullToSurface[SurfaceToFull[I]]=I;Rest.Add(FVec(InRest[SurfaceToFull[I]])); }
        for (auto& T:Faces) for (int32 I=0;I<3;++I) T[I]=FullToSurface[T[I]];
        SurfaceParticles.AddParticles(Rest.Num());
        Mesh.Init(MoveTemp(Faces),0,Rest.Num()-1,false);
        TSet<Chaos::TVec2<int32>> Disabled;
        TSet<int32> SurfaceVertices;
        for (const auto& T:Mesh.GetElements()) for (int32 I=0;I<3;++I) SurfaceVertices.Add(T[I]);
        for (int32 I:SurfaceVertices) for (int32 J:Mesh.GetNRing(I,3)) Disabled.Emplace(Chaos::TVec2<int32>(I,J));
        Constraints=MakeUnique<Chaos::Softs::FPBDCollisionSpringConstraints>(
            0,Rest.Num(),Mesh,&Rest,MoveTemp(Disabled),FReal(Thickness),FReal(Relaxation),FReal(0));
        if (UseGIA) Intersections=MakeUnique<Chaos::Softs::FPBDTriangleMeshCollisions>(0,Rest.Num(),Mesh,true,false);
    }

    bool ConfigureVolumeInterContacts(const TArray<int32>& FullGeometry)
    {
        if (FullGeometry.Num()!=FullParticleCount) return false;
        TArray<int32> Candidate;TMap<int32,double> SignedVolumes;
        for (int32 Full:SurfaceToFull)
        {
            if (FullGeometry[Full]<0 || FullGeometry[Full]>=256) return false;
            Candidate.Add(FullGeometry[Full]);
        }
        for (const auto& T:Mesh.GetElements())
        {
            if (Candidate[T[0]]!=Candidate[T[1]] || Candidate[T[0]]!=Candidate[T[2]]) return false;
            SignedVolumes.FindOrAdd(Candidate[T[0]])+=double(FVector3d::DotProduct(FVector3d(Rest[T[0]]),
                FVector3d::CrossProduct(FVector3d(Rest[T[1]]),FVector3d(Rest[T[2]]))))/6.;
        }
        for (const auto& Pair:SignedVolumes) if (FMath::Abs(Pair.Value)<1e-8) return false;
        Geometry=MoveTemp(Candidate);OutwardSign.Reset();
        for (const auto& Pair:SignedVolumes) OutwardSign.Add(Pair.Key,Pair.Value<0?-1.:1.);
        TraceInputPrefix=EmilContactTracePrefix();
        return true;
    }

    bool IsVolumeInter(int32 Index) const
    {
        if (!Geometry.Num()) return false;
        const auto& T=Pairs()[Index];
        return Geometry[T[0]]!=Geometry[T[1]];
    }

    bool EffectiveFlip(int32 Index) const
    {
        return IsVolumeInter(Index)?OutwardSign.FindChecked(Geometry[Pairs()[Index][1]])<0:
            Constraints->GetFlipNormals()[Geometry.Num()?NativePairIndices[Index]:Index];
    }

    FVec ContactDelta(const FParticles& P,int32 Index) const
    {
        if (!IsVolumeInter(Index)) return Constraints->GetDelta(P,Geometry.Num()?NativePairIndices[Index]:Index);
        const auto& T=Pairs()[Index];const auto& B=Barys()[Index];
        const FVec A=P.GetP(T[1]),C=P.GetP(T[2]),D=P.GetP(T[3]);
        const FVec N=VolumeNormals[Index];
        const FReal Gap=FVec::DotProduct(P.GetP(T[0])-(A*B[0]+C*B[1]+D*B[2]),N);
        const FReal Height=FReal(2*Thickness);
        if (Gap>=Height) return FVec(0);
        // Gradient of a point/triangle normal gap: [1,-b0,-b1,-b2].
        const FReal Denominator=P.InvM(T[0])+B[0]*B[0]*P.InvM(T[1])+
            B[1]*B[1]*P.InvM(T[2])+B[2]*B[2]*P.InvM(T[3]);
        return Denominator>FReal(1e-14)?N*(FReal(RelaxationSetting)*(Height-Gap)/Denominator):FVec(0);
    }

    void ApplyVolumeAwarePair(FParticles& P,int32 Index) const
    {
        const auto& T=Pairs()[Index];const auto& B=Barys()[Index];
        const FVec Delta=ContactDelta(P,Index);
        if (P.InvM(T[0])>0) P.SetP(T[0],P.GetP(T[0])+P.InvM(T[0])*Delta);
        for (int32 J=0;J<3;++J) if (P.InvM(T[J+1])>0)
            P.SetP(T[J+1],P.GetP(T[J+1])-P.InvM(T[J+1])*B[J]*Delta);
    }

    void Init(const FParticles& Particles,FReal)
    {
        ++InitCalls;
        SaveContactInput(Particles);
        CheckEmilContactBounds(Particles,TEXT("contact Init"));
        for (int32 I=0;I<SurfaceToFull.Num();++I)
        {
            const int32 Full=SurfaceToFull[I];
            SurfaceParticles.SetX(I,Particles.GetX(Full));SurfaceParticles.SetP(I,Particles.GetP(Full));
            SurfaceParticles.M(I)=Particles.M(Full);SurfaceParticles.InvM(I)=Particles.InvM(Full);
            // Cloth's optimized apply reads the packed PAndInvM mass copy.
            // The private surface array does not run evolution's pretransform
            // stage, which normally synchronizes this from DynamicParticles.
            SurfaceParticles.PAndInvM(I).InvM=Particles.InvM(Full);
            checkf(!FVector(SurfaceParticles.GetX(I)).ContainsNaN() && !FVector(SurfaceParticles.GetP(I)).ContainsNaN(),
                TEXT("Nonfinite current contact particles before native GIA/spatial search"));
        }
        if (Intersections)
        {
            TraceSolidStage(TEXT("GIA begin"));
            // GIA needs the complete closed boundary, including rigid caps.
            // Change only shadow classification while building geometry data;
            // restore actual masses before any contact detection/application.
            for (int32 I=0;I<Rest.Num();++I) SurfaceParticles.InvM(I)=1;
            Intersections->Init(SurfaceParticles,Constraints->GetThicknessWeighted());
            TraceSolidStage(TEXT("GIA end"));
            for (int32 I=0;I<Rest.Num();++I) SurfaceParticles.InvM(I)=Particles.InvM(SurfaceToFull[I]);
        }
        else Mesh.BuildSpatialHash(static_cast<const TArrayView<const FVec>&>(SurfaceParticles.XArray()),Spatial,FReal(4*Thickness));
        // In the pinned5.8 binary InitAllDynamic itself is not exported. This
        // exported compatibility overload constructs exactly that complete
        // submesh inside Chaos, preserving rigid faces and their full indices.
        PRAGMA_DISABLE_DEPRECATION_WARNINGS
        TraceSolidStage(TEXT("ClothPairs begin"));
        if (Intersections) Constraints->Init(SurfaceParticles,Intersections->GetDynamicSpatialHash(),
            Intersections->GetVertexGIAColors(),Intersections->GetTriangleGIAColors());
        else Constraints->Init(SurfaceParticles,Spatial,
                TConstArrayView<Chaos::Softs::FPBDTriangleMeshCollisions::FGIAColor>(),
                TArray<Chaos::Softs::FPBDTriangleMeshCollisions::FGIAColor>());
        PRAGMA_ENABLE_DEPRECATION_WARNINGS
        TraceSolidStage(TEXT("ClothPairs end"));
        TraceSolidStage(TEXT("SolidQueries init begin"));
        RefreshVolumePairs();
        TraceSolidStage(TEXT("SolidQueries init end"));
        RebuildConstraintOrder();
    }

    void Apply(FParticles& Particles,FReal Dt)
    {
        SaveContactInput(Particles,TEXT("-apply"));
        CheckEmilContactBounds(Particles,TEXT("before surface projection"));
        for (int32 I=0;I<SurfaceToFull.Num();++I) SurfaceParticles.SetP(I,Particles.GetP(SurfaceToFull[I]));
        for (int32 Pass=0;Pass<ProjectionPasses;++Pass)
        {
            if (Geometry.Num())
            {
                // Rebuild nearest geometry from predicted positions at every
                // projection block; never reuse an obsolete target face.
                TraceSolidStage(TEXT("SolidQueries apply begin"));
                RefreshVolumePairs();
                TraceSolidStage(TEXT("SolidQueries apply end"));
                RebuildConstraintOrder();
                TraceSolidStage(TEXT("Projection begin"));
                if (bStableOrder) for (int32 I:ConstraintOrder) ApplyVolumeAwarePair(SurfaceParticles,I);
                else for (int32 I=0;I<Pairs().Num();++I) ApplyVolumeAwarePair(SurfaceParticles,I);
                TraceSolidStage(TEXT("Projection end"));
            }
            else if (bStableOrder) Constraints->Apply(SurfaceParticles,Dt,ConstraintOrder);
            else Constraints->Apply(SurfaceParticles,Dt);
        }
        for (int32 I=0;I<SurfaceToFull.Num();++I) Particles.SetP(SurfaceToFull[I],SurfaceParticles.GetP(I));
        SaveContactInput(Particles,TEXT("-contact"));
        CheckEmilContactBounds(Particles,TEXT("after surface projection"));
    }

    FString Audit(const FParticles& Particles,bool Predicted=false) const
    {
        double MinimumGap=DBL_MAX;int32 Worst=INDEX_NONE;
        const auto& CurrentPairs=Pairs();
        const auto& CurrentBarys=Barys();
        for (int32 I=0;I<CurrentPairs.Num();++I)
        {
            const auto& T=CurrentPairs[I];
            auto Position=[&](int32 I){return Predicted?Particles.GetP(SurfaceToFull[I]):Particles.GetX(SurfaceToFull[I]);};
            const FVec A=Position(T[1]),B=Position(T[2]),C=Position(T[3]);
            const FVec Normal=IsVolumeInter(I)?VolumeNormals[I]:
                Chaos::TTriangle<FReal>(A,B,C).GetNormal()*(EffectiveFlip(I)?FReal(-1):FReal(1));
            const FVec Target=A*CurrentBarys[I][0]+B*CurrentBarys[I][1]+C*CurrentBarys[I][2];
            const double Gap=double(FVec::DotProduct(Position(T[0])-Target,Normal));
            if (Gap<MinimumGap) {MinimumGap=Gap;Worst=I;}
        }
        FString WorstJson=TEXT("null");
        if (Worst!=INDEX_NONE)
        {
            const auto& T=CurrentPairs[Worst];const auto& B=CurrentBarys[Worst];
            WorstJson=FString::Printf(TEXT("{\"particles\":[%d,%d,%d,%d],\"inverse_mass\":[%.12g,%.12g,%.12g,%.12g],\"bary\":[%.12g,%.12g,%.12g],\"normal_flipped\":%s}"),
                SurfaceToFull[T[0]],SurfaceToFull[T[1]],SurfaceToFull[T[2]],SurfaceToFull[T[3]],
                double(Particles.InvM(SurfaceToFull[T[0]])),double(Particles.InvM(SurfaceToFull[T[1]])),
                double(Particles.InvM(SurfaceToFull[T[2]])),double(Particles.InvM(SurfaceToFull[T[3]])),
                double(B[0]),double(B[1]),double(B[2]),EffectiveFlip(Worst)?TEXT("true"):TEXT("false"));
        }
        return FString::Printf(TEXT("{\"surface_particles\":%d,\"contact_pairs\":%d,\"thickness_per_surface_cm\":%.12g,\"relaxation\":%.12g,\"global_intersection_analysis\":%s,\"stable_order\":%s,\"projection_passes\":%d,\"inter_contact_law\":\"%s\",\"geometry_groups\":%d,\"solid_search_calls\":%d,\"last_solid_search_ms\":%.12g,\"total_solid_search_ms\":%.12g,\"maximum_cached_gap_violation_cm\":%.12g,\"worst_cached_pair\":%s,\"scope\":\"Current native particles against last detected pairs, not complete collision acceptance\"}"),
            Rest.Num(),CurrentPairs.Num(),Thickness,RelaxationSetting,bGIA?TEXT("true"):TEXT("false"),bStableOrder?TEXT("true"):TEXT("false"),ProjectionPasses,
            Geometry.Num()?TEXT("closest_closed_solid"):TEXT("two_sided_cloth"),OutwardSign.Num(),SolidSearchCalls,LastSolidSearchMs,TotalSolidSearchMs,FMath::Max(0.,2*Thickness-MinimumGap),*WorstJson);
    }
};
