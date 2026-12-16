from app import db


for section in db.list_sections():
    print(f"\n# {section}")
    for entry in db.get_section(section):
        print(f"\n## {entry['title']}")
        print(entry["content"])
