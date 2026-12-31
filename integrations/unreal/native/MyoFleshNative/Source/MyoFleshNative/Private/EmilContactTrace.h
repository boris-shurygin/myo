#pragma once

#include "CoreMinimal.h"
#include "Chaos/PBDSoftsSolverParticles.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

inline FString EmilContactTracePrefix()
{
    FString Prefix=FPlatformMisc::GetEnvironmentVariable(TEXT("MYO_NATIVE_CONTACT_TRACE"));
    if (Prefix.IsEmpty()) return Prefix;
    const FString Allowed=FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::LaunchDir(),TEXT(".cache/unreal")));
    checkf(!FPaths::IsRelative(Prefix) && FPaths::IsUnderDirectory(Prefix,Allowed),TEXT("Trace outside owned cache"));
    return Prefix;
}

inline void SaveEmilContactTrace(const Chaos::Softs::FSolverParticles& P,const FString& Prefix,
    const TCHAR* Stage,int32 Counter)
{
    if (Prefix.IsEmpty()) return;
    TArray<uint8> Bytes;
    const ANSICHAR Magic[8]={'M','Y','O','C','N','T','3','9'};
    const int32 Count=int32(P.Size());
    Bytes.Append(reinterpret_cast<const uint8*>(Magic),8);
    Bytes.Append(reinterpret_cast<const uint8*>(&Counter),4);
    Bytes.Append(reinterpret_cast<const uint8*>(&Count),4);
    for (int32 Predicted=0;Predicted<2;++Predicted) for (int32 I=0;I<Count;++I)
    {
        const FVector3f V(Predicted?P.GetP(I):P.GetX(I));
        static_assert(sizeof(FVector3f)==12);
        Bytes.Append(reinterpret_cast<const uint8*>(&V),12);
    }
    checkf(FFileHelper::SaveArrayToFile(Bytes,*(Prefix+Stage+FString::Printf(TEXT("-%d.bin"),Counter%2))),
        TEXT("Cannot preserve owned native stage input"));
}

/** Same1000cm bound already required by the Python boundary gate, checked
 * inside a native substep before a corrupt mesh can enter a spatial search.
 * This rejects a diagnostic; it never clamps/repairs particles or accepts FEM.
 */
inline void CheckEmilContactBounds(const Chaos::Softs::FSolverParticles& P,const TCHAR* Stage)
{
    for (int32 I=0;I<int32(P.Size());++I)
    {
        const FVector X(P.GetX(I)),Predicted(P.GetP(I));
        checkf(!X.ContainsNaN() && !Predicted.ContainsNaN() && X.GetAbsMax()<1000 && Predicted.GetAbsMax()<1000,
            TEXT("Native tissue bounds failed at %s particle%d X%s P%s"),Stage,I,*X.ToString(),*Predicted.ToString());
    }
}
