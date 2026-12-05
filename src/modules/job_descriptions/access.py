CANDIDATE_JD_READY = (
    "(item_type = 'CANDIDATE_JD' AND owner_user_id = :viewer_id "
    "AND status = 'DONE' AND structured_data IS NOT NULL)"
)


def job_access_condition(*, allow_inactive_catalog: bool = False) -> str:
    catalog = "item_type = 'JOB_DESCRIPTION'"
    if not allow_inactive_catalog:
        catalog += " AND listing_status = 'ACTIVE'"
    return f"(({catalog}) OR {CANDIDATE_JD_READY})"
