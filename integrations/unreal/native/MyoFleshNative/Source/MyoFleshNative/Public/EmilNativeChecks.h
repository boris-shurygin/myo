#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "EmilNativeChecks.generated.h"

class UDeformableTetrahedralComponent;
class UDeformableSolverComponent;

UCLASS()
class MYOFLESHNATIVE_API UEmilNativeChecks : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    /** Real installed Chaos implementation, isolated from anatomical authoring. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString ContactHessianAudit();

    /** Construct exactly the public Chaos convex used by bone collision. Read-only fixture. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString ConvexPlaneAudit(const TArray<FVector>& Vertices, const TArray<FVector>& Queries, int32 BuildMethod=0);

    /** Actual solver particles for this owner; validate simulation-space mapping at the caller. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static TArray<FVector> SolverPositions(UDeformableSolverComponent* Solver, UDeformableTetrahedralComponent* Component);

    /** Read actual rigid collision shapes after synchronous solver readback. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString LiveCollisionAudit(UDeformableSolverComponent* Solver, const TArray<FVector>& Queries);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString BoneFieldAudit(const TArray<FVector>& Vertices, const TArray<int32>& Triangles,
        const FTransform& GridToSource, double SpacingCm, const TArray<FVector>& Queries);

    /** Installed elastic residual/Hessian, with one free node and three fixed. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString ElasticTetAudit(const TArray<FVector>& Rest, const TArray<FVector>& Deformed, int32 FreeLocalIndex=1);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString MinimumVolumeFixture(const TArray<FVector>& Rest, const TArray<FVector>& Deformed, int32 FreeLocalIndex=1, double MinimumJ=.2);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString InstallMinimumVolume(UDeformableSolverComponent* Solver, UDeformableTetrahedralComponent* Component,
        const TArray<FVector>& Rest, const TArray<int32>& TetIndices, double MinimumJ=.2, int32 ProjectionPasses=1);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString MinimumVolumeState(UDeformableSolverComponent* Solver);

    /** Two nearby triangles: native detection/repulsion, including rigid faces. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString SurfaceContactFixture(bool PinFirstTriangle=false, double Relaxation=1., bool StableOrder=false);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString InstallSurfaceContact(UDeformableSolverComponent* Solver, UDeformableTetrahedralComponent* Component,
        const TArray<FVector>& Rest, const TArray<int32>& Triangles, double ThicknessCm=.02, bool UseGIA=false, double Relaxation=1., bool StableOrder=false, int32 ProjectionPasses=1);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString SurfaceContactState(UDeformableSolverComponent* Solver);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString ConfigureVolumeInterContacts(UDeformableSolverComponent* Solver,const TArray<int32>& VertexGeometry);

    /** One tetrahedron enters another: test the direction of native repulsion. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString SurfaceOverlapFixture(bool UseGIA=false, bool ReverseWinding=false);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString MinimumVolumeMeshFixture(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,
        const TArray<int32>& TetIndices,const TArray<double>& InverseMass,int32 ProjectionPasses=8);

    /** Contact-only response of a saved real boundary; no elastic/FEM step. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString SurfaceSnapshotFixture(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,
        const TArray<int32>& Triangles,const TArray<double>& InverseMass,bool StableOrder=false,int32 ProjectionPasses=1,bool DirectionDetails=false);

    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString VolumeSurfaceSnapshotFixture(const TArray<FVector>& Rest,const TArray<FVector>& Deformed,
        const TArray<int32>& Triangles,const TArray<double>& InverseMass,const TArray<int32>& VertexGeometry,
        bool StableOrder=false,int32 ProjectionPasses=1);

    /** Replay distinct current X and predicted P captured at native contact entry. */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString VolumePredictionSnapshotFixture(const TArray<FVector>& Rest,const TArray<FVector>& Positions,
        const TArray<FVector>& Predicted,const TArray<int32>& Triangles,const TArray<double>& InverseMass,
        const TArray<int32>& VertexGeometry);

    /** Diagnostic quasistatic restart after original rest constraints exist.
     * Requires paused synchronous solver and matching existing hard positions.
     * Rest geometry, material, mass and attachments are never changed.
     */
    UFUNCTION(BlueprintCallable, Category="Myo|NativeChecks")
    static FString RestoreQuasistaticPositions(UDeformableSolverComponent* Solver,
        UDeformableTetrahedralComponent* Component,const TArray<FVector>& Positions);
};
