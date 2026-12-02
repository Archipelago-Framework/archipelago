import base64
import struct

import pytest
from test_attractors import history, metadata

from archipelago import AttractorConfig
from archipelago.explainability.attractors.episodes import detect_episodes
from archipelago.explainability.attractors.locations import assign_locations


def match(*rows, epsilon=1.0, params=None):
    evaluations = [row for island, row in enumerate(rows) for row in (row, history(9, 9, island=island)[1])]
    stalls, _ = detect_episodes(evaluations, metadata(*([2] * len(rows))), AttractorConfig(min_stall_evaluations=1))
    representatives = assign_locations(list(reversed(stalls)), params or {}, epsilon)
    return representatives, [stall.episode for stall in stalls]


def test_continuous_matching_uses_original_coordinates_fixed_representatives_and_nearest_id() -> None:
    locations = ((0, 0), (1, 0), (0.5, 0), (0.6, 0.1), (1.9, 0.1), (2.5, 0.1), (0, 1.1))
    rows = [history(2, island=i)[0]._replace(genome_repr=list(x), genome_hash="same") for i, x in enumerate(locations)]
    representatives, episodes = match(*rows)
    a, b, c, d = representatives
    assert [rep.location for rep in representatives] == [[0, 0], [1, 0], [2.5, 0.1], [0, 1.1]]
    assert [ep.node_id for ep in episodes] == [a.id, b.id, a.id, b.id, b.id, c.id, d.id]
    assert [ep.island_id for ep in episodes] == list(range(len(rows)))
    assert all(ep.incumbent_fitness == 2 for ep in episodes)


@pytest.mark.parametrize("state", ["v", "sigma"])
def test_composite_encoding_uses_position_but_keeps_incumbent_provenance(state: str) -> None:
    encoding = "real_vector_velocity" if state == "v" else "real_vector_sigma"
    packed_position = base64.b64encode(struct.pack("<2d", 1, 2)).decode()
    packed_state = base64.b64encode(struct.pack("<2d", 4, 5)).decode()
    first = history(5)[0]._replace(genome_encoding=encoding, genome_repr={"x": [1, 2], state: [3, 4]})
    second = history(9, island=1)[0]._replace(
        genome_encoding=encoding, genome_repr_mode="compact", genome_repr={"x": packed_position, state: packed_state}
    )
    [node], episodes = match(first, second)
    assert node.location == [1, 2]
    assert [ep.node_id for ep in episodes] == [node.id, node.id]
    assert [ep.incumbent_genome_hash for ep in episodes] == [first.genome_hash, second.genome_hash]


@pytest.mark.parametrize(
    ("encoding", "first", "same", "different", "mode"),
    [
        ("bitstring", [1, 0, 1], "3:BQ==", [0, 0, 1], "compact"),
        ("permutation", [0, 1, 2], [0, 1, 2], [1, 2, 0], "full"),
        ("expression_tree", "add(x,1)", "add(x,1)", "add(1,x)", "full"),
    ],
)
def test_discrete_identity_uses_decoded_content_even_when_genome_hashes_collide(encoding, first, same, different, mode) -> None:
    rows = [
        history(3, island=i)[0]._replace(genome_encoding=encoding, genome_repr=location, genome_repr_mode=representation, genome_hash=digest)
        for i, (location, representation, digest) in enumerate([(first, "full", "x"), (same, mode, "y"), (different, "full", "x")])
    ]
    [a, b], episodes = match(*rows, epsilon=100)
    assert [ep.node_id for ep in episodes] == [a.id, a.id, b.id]


@pytest.mark.parametrize("bad_value", [[0.0], [0.0, float("inf")], [0.0, "bad"], {"x": [1.0, 2.0]}])
def test_invalid_continuous_location_keeps_the_episode_and_its_fitness(bad_value) -> None:
    row = history(2)[0]._replace(genome_repr=bad_value)
    nodes, [episode] = match(row, params={"dimension": 2})
    assert nodes == []
    assert (episode.node_id, episode.location_status, episode.incumbent_fitness) == (None, "unavailable", 2)
