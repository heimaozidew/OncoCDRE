TAXONOMY = {
    "kinship":          ["P22", "P25", "P26", "P40", "P3373"],
    "person_location":  ["P19", "P20", "P551", "P937", "P740"],
    "person_affiliation": ["P39", "P54", "P69", "P102", "P108", "P463", "P241"],
    "person_attribute": ["P27", "P140", "P172", "P1412"],
    "creative_role":    ["P50", "P57", "P58", "P86", "P161", "P162", "P170", "P175", "P676", "P674", "P800", "P737"],
    "work_attribute":   ["P136", "P179", "P364", "P400", "P495", "P840", "P1441", "P118", "P449", "P264"],
    "org_structure":    ["P112", "P127", "P137", "P355", "P749", "P123", "P176", "P178", "P272", "P1056", "P159"],
    "leadership":       ["P6", "P35", "P488", "P194"],
    "geo_admin":        ["P17", "P30", "P36", "P131", "P150", "P276", "P1376", "P190", "P205", "P206", "P403", "P706", "P1001", "P1336"],
    "temporal":         ["P571", "P576", "P577", "P580", "P582", "P585", "P569", "P570"],
    "part_whole":       ["P361", "P527", "P279", "P31", "P171"],
    "sequence":         ["P155", "P156", "P1365", "P1366", "P807"],
    "events":           ["P607", "P710", "P1344"],
    "misc":             ["P37", "P166", "P1198"],
}


N_PARENTS = 14
PARENT_NAMES = ['kinship', 'person_location', 'person_affiliation', 'person_attribute', 'creative_role',
                'work_attribute', 'org_structure', 'leadership', 'geo_admin', 'temporal', 'part_whole',
                'sequence', 'events', 'misc']
CHILD_OF = [8, 8, 3, 8, 9, 4, 9, 9, 4, 5, 10, 10, 5, 1, 9, 2, 2, 2, 0, 0, 8, 4, 5, 8, 2, 0, 12, 4, 6, 0,
            5, 12, 8, 6, 4, 6, 1, 3, 11, 5, 12, 7, 2, 8, 11, 4, 13, 7, 6, 3, 4, 5, 4, 7, 5, 8, 4, 13, 2,
            10, 8, 9, 6, 9, 6, 4, 6, 6, 1, 8, 9, 6, 5, 5, 6, 3, 8, 10, 8, 10, 0, 7, 9, 1, 5, 11, 4, 8, 6,
            1, 2, 11, 4, 8, 11, 13]


def build_ancestor_matrix(rel2id):

    parents = list(TAXONOMY.keys())
    pidx = {p: i for i, p in enumerate(parents)}
    R = len(rel2id) - 1 if "Na" in rel2id or "" in rel2id else len(rel2id)
    child_of = [-1] * R
    covered = 0
    for parent, leaves in TAXONOMY.items():
        for pid in leaves:
            if pid in rel2id:
                leaf_i = rel2id[pid] - 1
                if 0 <= leaf_i < R:
                    child_of[leaf_i] = pidx[parent]; covered += 1
    return child_of, parents, R, len(parents), covered


if __name__ == "__main__":
    import json, sys
    all_leaves = [p for v in TAXONOMY.values() for p in v]
    print("coarse parents:", len(TAXONOMY), "| leaves covered:", len(all_leaves), "| dup:", len(all_leaves) - len(set(all_leaves)))
    rel = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else None
    if rel:
        missing = [p for p in rel if p not in all_leaves and p not in ("Na", "")]
        print("relations NOT in taxonomy:", missing)
        multi = [p for p in TAXONOMY for pid in TAXONOMY[p] if pid not in rel]
        print("taxonomy P-ids not in rel set:", multi)
