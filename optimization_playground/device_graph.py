"""Compatibility CLI for the integrated core region planner."""
from tplmachine.region_planner import (
    tensor_bytes, graph_view, region_contract, regions, validate_book, match, plan, main,
)

if __name__=='__main__':raise SystemExit(main())
