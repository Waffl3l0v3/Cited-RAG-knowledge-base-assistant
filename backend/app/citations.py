def get_citations(results):
    source="Sources: \n"
    i=1
    for doc,_score in results:
        source+=f"[{i}] {doc.metadata['source'].split("\\")[-1]}, Page: {doc.metadata['page_label']}, (Score:{_score:.2f})\n"
        i+=1
    return source