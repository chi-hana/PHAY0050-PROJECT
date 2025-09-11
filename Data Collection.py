#!/usr/bin/env python
# coding: utf-8

# In[23]:


get_ipython().system('pip install biopython')


# In[24]:


from Bio import Entrez
Entrez.email = "ucnvh80@ucl.ac.uk"  # replace with your real email

handle = Entrez.esearch(db="pmc", term="acne AND open access[filter]", retmax=5)
record = Entrez.read(handle)
handle.close()

print(record)


# In[16]:


import os
import time
import requests
from lxml import etree
from Bio import Entrez
from requests.exceptions import RequestException

Entrez.email = "ucnvh80@ucl.ac.uk"


# In[17]:


# --- SEARCH ---
def search_pubmed(query, retmax=10):
    try:
        handle = Entrez.esearch(db="pmc", term=f"{query} AND open access[filter]", retmax=retmax)
        record = Entrez.read(handle)
        handle.close()
        return record["IdList"]
    except Exception as e:
        print(f"Search failed for '{query}': {e}")
        return []


# In[18]:


# --- FETCH XML ---
def fetch_article_xml(pmcid):
    url = f"https://www.ncbi.nlm.nih.gov/pmc/oai/oai.cgi?verb=GetRecord&identifier=oai:pubmedcentral.nih.gov:{pmcid}&metadataPrefix=pmc"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            return response.content
        print(f"XML fetch failed for {pmcid} (HTTP {response.status_code})")
    except RequestException as e:
        print(f"Request error for {pmcid}: {e}")
    return None


# In[19]:


# --- PARSE XML ---
def extract_text_from_xml(xml_content):
    try:
        tree = etree.fromstring(xml_content)

        def safe_tag(tag_string):
            return tag_string.split('}')[-1] if isinstance(tag_string, str) and '}' in tag_string else tag_string

        title = abstract = body = None

        for elem in tree.iter():
            tag_name = safe_tag(elem.tag)
            if tag_name == "article-title" and title is None:
                title = "".join(elem.itertext())
            elif tag_name == "abstract" and abstract is None:
                abstract = "".join(elem.itertext())
            elif tag_name == "body" and body is None:
                body = "".join(elem.itertext())

        if not (title or abstract or body):
            return None

        return "\n\n".join([
            f"Title: {title.strip()}" if title else "",
            f"Abstract: {abstract.strip()}" if abstract else "",
            f"Body: {body.strip()}" if body else "",
        ])
    except Exception as e:
        print(f"⚠️ XML parsing failed: {e}")
        return None


# In[20]:


# --- RUN FOR MULTIPLE QUERIES ---
def get_articles_for_queries(queries, retmax=10, base_dir="acne_articles_500"):
    os.makedirs(base_dir, exist_ok=True)

    for query in queries:
        folder_name = query.replace(" ", "_").replace("AND", "and").replace("/", "_")
        subfolder = os.path.join(base_dir, folder_name)
        os.makedirs(subfolder, exist_ok=True)

        print(f"\n🔍 Query: {query}")
        pmc_ids = search_pubmed(query, retmax=retmax)
        print(f"Found {len(pmc_ids)} open access articles.")

        for i, pmcid in enumerate(pmc_ids):
            print(f"Fetching {i+1}/{len(pmc_ids)}: {pmcid}")
            xml = fetch_article_xml(pmcid)
            if not xml:
                print(f"❌ Skipping {pmcid} (no XML)")
                continue

            text = extract_text_from_xml(xml)
            if not text:
                print(f"⚠️ Skipping {pmcid} (no extractable text)")
                continue

            try:
                with open(os.path.join(subfolder, f"{pmcid}.txt"), "w", encoding="utf-8") as f:
                    f.write(text)
                print(f"✅ Saved {pmcid}")
            except Exception as e:
                print(f"❌ Save failed for {pmcid}: {e}")

            time.sleep(1.0)  # Respect NCBI servers


# In[21]:


# --- YOUR QUERIES ---
queries = [
    "acne AND causes",
    "acne AND pathophysiology",
    "acne AND inflammation",
    "acne AND hormonal acne",
    "acne AND skincare routine",
    "acne AND skincare ingredients",
    "acne AND topical treatments",
    "acne AND clinical guidelines",
    "acne AND ethnic differences",
    "acne AND pigmentation"
]

# --- RUN ---
get_articles_for_queries(queries, retmax=50, base_dir="acne_articles_500")


# In[22]:


import os

base_dir = "acne_articles_500"  # Main folder containing subfolders
output_file = "acne_merged_500.txt"

with open(output_file, "w", encoding="utf-8") as outfile:
    for root, _, files in os.walk(base_dir):
        for filename in sorted(files):
            if filename.endswith(".txt"):
                file_path = os.path.join(root, filename)
                with open(file_path, "r", encoding="utf-8") as infile:
                    content = infile.read().strip()
                    if content:
                        outfile.write(content)
                        outfile.write("\n\n" + "="*100 + "\n\n")  # Separator between articles

print(f"✅ Merged file saved as: {output_file}")

