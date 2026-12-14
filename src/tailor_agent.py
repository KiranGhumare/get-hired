from langchain_core.tools import tool
import requests
import json
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

# go to the link of the posting and scrape the webpage to gather info about job posting
# paste all the job postings in one page and trigger the resume-builder workflow
# after the workflow is completed, another agent will start uploading the corresponding resumes to my google drive. 

class JobPosting(BaseModel):
    title: str
    company: str
    location: str | None = None
    employment_type: str | None = None
    description: str
    requirements: list[str] = Field(default_factory=list)
    apply_url: str | None = None

extractor = ChatOpenAI(model="gpt-6-luna").with_structured_output(JobPosting)

def _from_json_ld(soup: BeautifulSoup, url: str) -> JobPosting | None:
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data])
        for item in items:
            if isinstance(item, dict) and item.get("@type") == "JobPosting":
                org = item.get("hiringOrganization") or {}
                loc = item.get("jobLocation") or {}
                if isinstance(loc, list):
                    loc = loc[0] if loc else {}
                addr = loc.get("address", {}) if isinstance(loc, dict) else {}
                return JobPosting(
                    title=item.get("title", ""),
                    company=org.get("name", "") if isinstance(org, dict) else str(org),
                    location=addr.get("addressLocality") if isinstance(addr, dict) else None,
                    employment_type=str(item.get("employmentType") or "") or None,
                    description=BeautifulSoup(item.get("description", ""), "html.parser").get_text("\n"),
                    apply_url=item.get("url") or url,
                )
    return None

@tool
def get_job_posting(url: str) -> dict:
    """Fetch a job posting page and return its structured details (title, company, description, requirements)."""
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    posting = _from_json_ld(soup, url)
    if posting is None:
        for t in soup(["script", "style", "nav", "footer", "header"]):
            t.decompose()
        text = soup.get_text("\n", strip=True)[:15000]  # keep token cost bounded
        posting = extractor.invoke(f"Extract the job posting from this page (URL: {url}):\n\n{text}")
    return posting.model_dump()