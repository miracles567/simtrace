from mcp.server.fastmcp import FastMCP

from simtrace.evidence import RunPair, SearchResults, compare, search

mcp = FastMCP("simtrace", log_level="WARNING")


@mcp.tool()
def compare_runs(candidate_id: str, baseline_id: str = "baseline") -> RunPair:
    """Read two comparable synthetic MuJoCo run snapshots."""
    return compare(candidate_id, baseline_id)


@mcp.tool()
def search_manual(query: str, limit: int = 3) -> SearchResults:
    """Retrieve ranked troubleshooting passages from the bundled bilingual manual."""
    return search(query, limit)


if __name__ == "__main__":
    mcp.run(transport="stdio")
