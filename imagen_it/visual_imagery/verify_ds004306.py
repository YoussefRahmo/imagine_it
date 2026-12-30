"""Stage-0 verification report for ds004306."""
from __future__ import annotations

import json
from pathlib import Path

import mne
import pandas as pd

from .loader import read_bids_events, summarize_events


def verify_subject(dataset_path: Path, subject: str = "sub-03") -> dict[str, object]:
    """Print and return subject/channel/event facts without making scientific claims."""
    dataset_path = Path(dataset_path)
    event_files = sorted((dataset_path / subject).glob("**/*_events.tsv"))
    set_files = sorted((dataset_path / subject).glob("**/*_eeg.set"))
    if not event_files:
        raise FileNotFoundError(f"No events.tsv found for {subject}")
    event_summary = summarize_events(event_files[0])
    result: dict[str, object] = {
        "subject": subject,
        "event_file": str(event_files[0]),
        "events": event_summary,
    }
    if set_files:
        set_path = set_files[0]
        eeg_json = set_path.with_name(set_path.name.replace("_eeg.set", "_eeg.json"))
        if eeg_json.exists():
            metadata = json.loads(eeg_json.read_text(encoding="utf-8"))
            result["sampling_rate_hz"] = metadata.get("SamplingFrequency")
            result["channel_count"] = metadata.get("EEGChannelCount")
            result["eeg_reference"] = metadata.get("EEGReference")
        result["set_file"] = str(set_path)
        channels = set_path.with_name(set_path.name.replace("_eeg.set", "_channels.tsv"))
        if channels.exists():
            channel_table = pd.read_csv(channels, sep="\t")
            result["channel_names"] = tuple(channel_table["name"].astype(str).tolist())
    return result


def main() -> int:
    """Run one downloaded-subject verification and print a JSON summary."""
    dataset = Path(__file__).resolve().parents[2] / "data" / "ds004306"
    report = verify_subject(dataset)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
