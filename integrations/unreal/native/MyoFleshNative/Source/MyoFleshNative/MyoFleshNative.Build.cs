using UnrealBuildTool;

public class MyoFleshNative : ModuleRules
{
    public MyoFleshNative(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] {"Core", "CoreUObject", "Engine"});
        PrivateDependencyModuleNames.AddRange(new[] {"Chaos", "ChaosCore", "ChaosFlesh", "ChaosFleshEngine",
            "GeometryCollectionEngine", "GeometryCore", "DataflowEngine", "PhysicsCore"});
    }
}
