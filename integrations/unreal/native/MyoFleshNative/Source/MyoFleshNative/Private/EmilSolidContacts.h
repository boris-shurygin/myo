#pragma once

#include "CoreMinimal.h"
#include "Chaos/PBDSoftsSolverParticles.h"

/** Closest-boundary point/solid constraints. Geometry labels identify physical
 * volumes (including all their boundary components), never individual faces.
 * This is a candidate extension of Flesh, not an Epic anatomical contact rig.
 */
struct FEmilSolidPair
{
    Chaos::TVec4<int32> Particles;
    Chaos::Softs::FSolverVec3 Bary;
    Chaos::Softs::FSolverVec3 Normal;
};

bool BuildEmilSolidPairs(const Chaos::Softs::FSolverParticles& Particles,
    const TArray<Chaos::TVec3<int32>>& Faces,const TArray<int32>& Geometry,
    const TMap<int32,double>& OutwardSigns,double Height,TArray<FEmilSolidPair>& Pairs);
