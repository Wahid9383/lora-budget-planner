"""Per-workload time limits."""

from dataclasses import asdict, dataclass


def workload_scope(cfg):
    return (f"seq{cfg['data']['sequence_length']} microbatch{cfg['train']['microbatch']} "
            f"accumulation{cfg['train']['accumulation']} eager blocking fixed-layout comparison only")


@dataclass(frozen=True)
class WorkloadLimits:
    allocation_seconds: int
    correctness_seconds: int
    profile_seconds: int
    fit_seconds: int
    validation_seconds: int
    tuning_seconds: int
    final_seconds: int
    endurance_seconds: int
    shutdown_seconds: int
    short_process_seconds: int
    final_process_seconds: int
    endurance_process_seconds: int

    def to_dict(self):
        result = asdict(self)
        result["maximum_stage_seconds"] = sum(result[k] for k in (
            "correctness_seconds", "profile_seconds", "fit_seconds", "validation_seconds",
            "tuning_seconds", "final_seconds", "endurance_seconds", "shutdown_seconds"))
        if result["maximum_stage_seconds"] >= self.allocation_seconds:
            raise ValueError("Stage ceilings must leave allocation startup/report headroom")
        return result


def workload_limits(cfg):
    length = cfg["data"]["sequence_length"]
    if length==512 and (cfg["train"].get("microbatch"),cfg["train"].get("accumulation")) in ((1,8),(2,4),(4,2)):
        return WorkloadLimits(86400,1800,10800,1800,3600,7200,28800,14400,300,300,900,2700)
    if length == 512:
        return WorkloadLimits(43200, 900, 8100, 600, 3600, 10800, 14400, 3600, 120, 180, 360, 1200)
    if length == 1024:
        return WorkloadLimits(57600, 900, 10800, 900, 5400, 10800, 21600, 3600, 300, 300, 600, 1800)
    if length == 2048:
        return WorkloadLimits(86400, 900, 19800, 1200, 10800, 14400, 28800, 8400, 300, 600, 1200, 2400)
    raise ValueError("No predeclared execution ceilings for this sequence length")
