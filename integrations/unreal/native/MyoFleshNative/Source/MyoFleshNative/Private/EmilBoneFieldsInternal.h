#pragma once

#include "CoreMinimal.h"
#include "Chaos/Levelset.h"

TUniquePtr<Chaos::FLevelSet> BuildEmilBoneField(const TArray<FVector>& Vertices,
    const TArray<int32>& Triangles, const FTransform& GridToSource, double SpacingCm, FString& Error);
