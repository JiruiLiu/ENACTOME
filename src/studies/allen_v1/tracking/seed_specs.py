"""Parse comma-separated seeds and half-open seed ranges."""
def parse_seed_spec(value: str) -> list[int]:
    seeds: list[int] = []
    for part in str(value).split(','):
        part = part.strip()
        if not part:
            continue
        if ':' in part:
            start, end = part.split(':', 1)
            seeds.extend(range(int(start), int(end)))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError('seed specification is empty')
    return sorted(set(seeds))
