from typing import Literal
from langchain_core.tools import tool
from jobspy import scrape_jobs

@tool
def search_job_postings(
    type: Literal["fulltime", "parttime", "contract", "temporary", "internship", "perdiem", "other", "volunteer"],
    domain: str,
    hours_old: int,
    location: str,
):
    """Search LinkedIn for job postings with given parameters"""
    df = scrape_jobs(
        site_name=["linkedin"],
        search_term=domain,
        job_type=type,
        hours_old=hours_old,
        location=location,
        results_wanted=10,
        linkedin_fetch_description=True,  # full description, which the tailor agent needs
        country_indeed="USA",
    )
    cols = ["site", "title", "company", "location", "date_posted", "job_url", "description"]
    return df[cols].fillna("").to_dict(orient="records")




