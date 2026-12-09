"""The fake HTCondor and Slurm commands."""

import subprocess

import pytest

from tests.fakes.scheduler import MODE_VARIABLE


def run(args, cwd=None):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)


def write_job(directory, body="echo hello > out.txt\necho '0 0' > pyvtst-status\n"):
    directory.mkdir(parents=True)
    (directory / "job.sh").write_text("#!/bin/sh\n" + body)
    (directory / "in.txt").write_text("input")
    return directory


def condor_submit(directory, transfer=True):
    lines = [
        "executable = job.sh",
        f"initialdir = {directory}",
        "output = condor.out",
        "request_cpus = 2",
        f"should_transfer_files = {'YES' if transfer else 'NO'}",
        "transfer_input_files = in.txt",
        "queue",
    ]
    (directory / "job.sub").write_text("\n".join(lines) + "\n")
    result = run(["condor_submit", "-terse", "job.sub"], cwd=directory)
    assert result.returncode == 0
    return result.stdout


def test_htcondor_runs_a_job_in_another_directory(fake_htcondor, tmp_path):
    directory = write_job(tmp_path / "job", "pwd > where.txt\ncat in.txt > copy.txt\n")
    out = condor_submit(directory)
    identifier = out.split(".")[0]
    assert out.strip() == f"{identifier}.0 - {identifier}.0"
    fake_htcondor.wait_until_ended()
    assert (directory / "where.txt").read_text().strip() != str(directory)
    assert (directory / "copy.txt").read_text() == "input"
    history = run(
        [
            "condor_history",
            identifier,
            "-af:t",
            "ClusterId",
            "JobStatus",
            "ExitCode",
            "RemoveReason",
        ]
    )
    assert history.stdout == f"{identifier}\t4\t0\tundefined\n"
    assert run(["condor_q", identifier, "-af:t", "ClusterId"]).stdout == ""


def test_htcondor_without_transfer_runs_in_place(fake_htcondor, tmp_path):
    directory = write_job(tmp_path / "job", "pwd > where.txt\n")
    condor_submit(directory, transfer=False)
    fake_htcondor.wait_until_ended()
    assert (directory / "where.txt").read_text().strip() == str(directory.resolve())


def test_htcondor_idle_held_and_removed(fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    identifier = condor_submit(write_job(tmp_path / "job")).split(".")[0]
    fields = ["-af:t", "ClusterId", "JobStatus", "HoldReason"]
    assert (
        run(["condor_q", identifier, *fields]).stdout == f"{identifier}\t1\tundefined\n"
    )
    fake_htcondor.change(identifier, status="held", hold_reason="Error from slot")
    assert run(["condor_q", identifier, *fields]).stdout == (
        f"{identifier}\t5\tError from slot\n"
    )
    assert run(["condor_rm", identifier]).returncode == 0
    assert run(["condor_q", identifier, *fields]).stdout == ""
    history = run(
        ["condor_history", identifier, "-af:t", "ClusterId", "JobStatus", "HoldReason"]
    )
    assert history.stdout == f"{identifier}\t3\tundefined\n"
    assert [c[0] for c in fake_htcondor.calls()].count("condor_rm") == 1


def sbatch(directory):
    script = directory / "job.sh"
    text = script.read_text()
    script.write_text(
        text.replace(
            "#!/bin/sh\n",
            f"#!/bin/sh\n#SBATCH --chdir={directory}\n#SBATCH --mem=100M\n",
            1,
        )
    )
    result = run(["sbatch", "--parsable", "job.sh"], cwd=directory)
    assert result.returncode == 0
    return result.stdout.strip()


def test_slurm_runs_a_job(fake_slurm, tmp_path):
    directory = write_job(tmp_path / "job", "pwd > where.txt\n")
    identifier = sbatch(directory)
    assert identifier.isdigit()
    fake_slurm.wait_until_ended()
    assert (directory / "where.txt").read_text().strip() == str(directory.resolve())
    assert fake_slurm.job(identifier)["description"]["mem"] == "100M"
    sacct = run(
        ["sacct", "-n", "-P", "-X", "-j", identifier, "-o", "JobID,State,ExitCode"]
    )
    assert sacct.stdout == f"{identifier}|COMPLETED|0:0\n"


def test_slurm_queue_and_cancel(fake_slurm, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    identifier = sbatch(write_job(tmp_path / "job"))
    queue = run(["squeue", "-h", "-o", "%i|%T|%r", "-j", identifier])
    assert queue.stdout == f"{identifier}|PENDING|None\n"
    run(["scancel", identifier])
    queue = run(["squeue", "-h", "-o", "%i|%T|%r", "-j", identifier])
    assert queue.returncode == 1
    assert "Invalid job id" in queue.stderr
    sacct = run(
        ["sacct", "-n", "-P", "-X", "-j", identifier, "-o", "JobID,State,ExitCode"]
    )
    assert sacct.stdout.startswith(f"{identifier}|CANCELLED by")


@pytest.mark.parametrize("state", ["TIMEOUT", "OUT_OF_MEMORY"])
def test_slurm_final_states(fake_slurm, tmp_path, monkeypatch, state):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    identifier = sbatch(write_job(tmp_path / "job"))
    fake_slurm.change(identifier, status="completed", slurm_state=state)
    sacct = run(
        ["sacct", "-n", "-P", "-X", "-j", identifier, "-o", "JobID,State,ExitCode"]
    )
    assert sacct.stdout.split("|")[1] == state
