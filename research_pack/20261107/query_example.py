"""Small, offline usage example. Run next to tpl_catalog.py and the JSON files."""
import json
from pathlib import Path
from tpl_catalog import Catalog


def main() -> None:
    catalog = Catalog(Path(__file__).resolve().parent)

    # The program inspects all four JSON inputs; print only the counts.
    print(json.dumps(catalog.summary(), ensure_ascii=False, indent=2))

    # One ID and two selected fields. No full-catalog output.
    print(json.dumps(catalog.get("F01", fields=["title", "priority"]),
                     ensure_ascii=False, indent=2))

    # A bounded page of P0 candidates, not all 23 candidate families.
    page = catalog.find("candidate", where={"priority": "P0"},
                        fields=["title", "priority", "kind"], limit=3)
    print(json.dumps(page, ensure_ascii=False, indent=2))

    # Three Ring seeds exist, but request only one sample.
    print(json.dumps(catalog.find("seed", where={"candidate_id": "F01", "routing": "Ring"},
                                  limit=1), ensure_ascii=False, indent=2))

    # To implement a new rule, retrieve ONE card. It includes required tests,
    # constraints and the relevant source records, without opening report 01.
    card = catalog.card("F01", scenario_id="R01")
    print("Loaded implementation card:", card["candidate"]["id"])
    # Display card only when that rule is being implemented:
    # print(json.dumps(card, ensure_ascii=False, indent=2))

    # A verified implementation would consume these inputs in normal Python code.
    # This example intentionally performs NO compilation and NO NPU execution.
    processed = 0
    for seed in catalog.iter_seeds("F01"):
        params = seed["parameters"]
        assert params["chunk"] == params["input"] // params["parts"]
        # Submit params to an already implemented, validated RuleBundle here.
        # Upstream timing values are not present in params.
        processed += 1
    print(f"Checked {processed} seed configurations without printing their records.")

    # Troubleshooting only, not part of a normal successful execution:
    # section = catalog.reference("F01", max_chars=4000)
    # print(section["text"])
    # If section['next_offset'] is not None, request the rest before relying on
    # an incomplete section for safety-critical implementation decisions.


if __name__ == "__main__":
    main()
