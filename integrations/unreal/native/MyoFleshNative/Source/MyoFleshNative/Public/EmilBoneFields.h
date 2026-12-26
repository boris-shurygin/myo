#pragma once

#include "CoreMinimal.h"
#include "ChaosFlesh/ChaosDeformableCollisionsActor.h"
#include "ChaosFlesh/ChaosDeformableCollisionsComponent.h"
#include "EmilBoneFields.generated.h"

USTRUCT()
struct FEmilBoneFieldSource
{
    GENERATED_BODY()
    UPROPERTY() TObjectPtr<UStaticMeshComponent> Body;
    UPROPERTY() TArray<FVector> Vertices;
    UPROPERTY() TArray<int32> Triangles;
    UPROPERTY() FTransform GridToSource;
    UPROPERTY() double SpacingCm=.04;
};

/** One native Chaos level set per original bone, without internal convex seams. */
UCLASS()
class MYOFLESHNATIVE_API UEmilBoneFieldsComponent : public UDeformableCollisionsComponent
{
    GENERATED_BODY()
public:
    UEmilBoneFieldsComponent(const FObjectInitializer& ObjectInitializer);
    UPROPERTY() TArray<FEmilBoneFieldSource> Fields;

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    bool ConfigureField(UStaticMeshComponent* Body, const TArray<FVector>& Vertices,
        const TArray<int32>& Triangles, const FTransform& GridToSource, double SpacingCm=.04);

    virtual FDataMapValue NewDeformableData() override;
};

UCLASS()
class MYOFLESHNATIVE_API AEmilBoneFieldsActor : public ADeformableCollisionsActor
{
    GENERATED_BODY()
public:
    AEmilBoneFieldsActor(const FObjectInitializer& ObjectInitializer);
};
