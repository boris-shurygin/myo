"""User requests and readable telemetry; this module never changes physical state."""

import math


class Controls:
    def __init__(self, packet, *, mode="manual", command_limits_rad=None):
        joint = packet["joints"][0]
        self.physical_limits = tuple(joint["limits_rad"])
        bounds = command_limits_rad if command_limits_rad is not None else self.physical_limits
        if len(bounds)!=2 or any(value is None for value in bounds):
            raise ValueError("An unbounded physical joint needs an explicit viewer command domain")
        self.limits = tuple(float(value) for value in bounds)
        if self.physical_limits[0] is not None: self.limits = (max(self.limits[0],float(self.physical_limits[0])),self.limits[1])
        if self.physical_limits[1] is not None: self.limits = (self.limits[0],min(self.limits[1],float(self.physical_limits[1])))
        if (len(self.limits)!=2 or not all(math.isfinite(value) for value in self.limits)
                or self.limits[0]>=self.limits[1]):
            raise ValueError("The viewer must use a finite nonempty command domain")
        self.target = float(packet["command"]["requested_target_angle_rad"])
        self.effort = float(packet["command"]["trigger"])
        if not self.limits[0]<=self.target<=self.limits[1] or not 0.<=self.effort<=1.:
            raise ValueError("The initial physics command is outside its published domain")
        self.coactivation = 0.
        self.paused = False
        self.details = False
        self.mode = mode
        self.payload_mass_kg = float(packet["payload_mass_kg"])

    def update(self, delta_s, down, pressed):
        """Read current key state each callback; never latch held effort keys."""
        delta_s = min(.1,max(0.,float(delta_s)))
        if pressed("SpaceBar"):
            self.paused = not self.paused
        if pressed("H"):
            self.details = not self.details
        angle_direction = int(down("Up"))-int(down("Down"))
        effort_direction = int(down("Right"))-int(down("Left"))
        if angle_direction or effort_direction or pressed("Z") or pressed("X") or down("C"):
            self.mode = "manual"
        self.target = max(self.limits[0],min(self.limits[1],
            self.target+angle_direction*math.radians(45.)*delta_s))
        self.effort = max(0.,min(1.,self.effort+effort_direction*.5*delta_s))
        if pressed("Z"): self.effort = 0.
        if pressed("X"): self.effort = 1.
        self.coactivation = .16 if down("C") else 0.
        increase = any(pressed(name) for name in ("Add", "Equals"))
        decrease = any(pressed(name) for name in ("Subtract", "Hyphen"))
        if increase != decrease:
            self.payload_mass_kg = max(0., min(10., self.payload_mass_kg + (.5 if increase else -.5)))

    def request(self):
        return {"target_angle_rad":self.target,"effort":self.effort,
            "coactivation":self.coactivation,"paused":self.paused,"mode":self.mode,
            "payload_mass_kg": self.payload_mass_kg}


def telemetry_text(envelope, controls):
    packet = envelope["packet"]
    joint = packet["joints"][0]
    actual = math.degrees(joint["angle_rad"])
    target = math.degrees(joint["target_angle_rad"])
    requested = math.degrees(controls.target)
    acknowledged = math.degrees(packet["command"]["requested_target_angle_rad"])
    if not controls.details:
        activations = {muscle["name"]:muscle["activation"] for muscle in packet["muscles"]}
        biceps = (activations["BIClong"]+activations["BICshort"])/2.
        triceps = sum(activations[name] for name in ("TRIlong","TRIlat","TRImed"))/3.
        return (f"Elbow {actual:.1f} / target {requested:.1f} deg | Effort {controls.effort:.2f} | "
            f"Activation BIC {biceps:.2f} BRA {activations['BRA']:.2f} TRI {triceps:.2f}"+
            f"\nLoad {packet['payload_mass_kg']:.1f} kg / request {controls.payload_mass_kg:.1f} kg | +/- 0.5 kg"+
            (" | PAUSED" if controls.paused else "")+
            "\nArrows target/effort | Z release X full C coactivate | 1/2/3 layers 4 physics | H details"+
            "\nRMB orbit Wheel zoom | Space pause R reset | Esc exit")
    lines = [
        "MUJOCO / "+controls.mode.upper()+(" / PAUSED" if controls.paused else ""),
        f"Elbow {actual:.1f} deg | filtered target {target:.1f} | request {requested:.1f} | acknowledged {acknowledged:.1f}",
        f"Effort preference {controls.effort:.2f} | physical command {packet['command']['trigger']:.2f}",
        f"Load {packet['payload_mass_kg']:.1f} kg | requested {controls.payload_mass_kg:.1f} kg | +/- 0.5 kg",
        "Muscle: excitation / delayed / activation | tendon N | strain % | capacity %",
    ]
    for muscle in packet["muscles"]:
        lines.append(f"{muscle['name']}: {muscle['excitation_command']:.2f} / "
            f"{muscle['excitation_delayed']:.2f} / {muscle['activation']:.2f} | "
            f"{muscle['tendon_force_N']:.1f} N | {100*muscle['tendon_strain']:.2f}% | "
            f"{100*muscle['remaining_capacity']:.1f}%")
    lines.append("Up/Down target | Left/Right effort | Z release X full | C coactivate | Space pause")
    lines.append("1 Muscles 2 Fat 3 Skin 4 Physics | RMB orbit Wheel zoom R camera reset | H compact | Esc exit")
    return "\n".join(lines)
