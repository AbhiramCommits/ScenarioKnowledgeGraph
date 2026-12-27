# ScenarioKnowledgeGraph

I turn driving logs into a graph of what happened (who cut in, who crossed, who braked) and search it for scenes.
The data is 4,000 real 11-second scenarios from the Argoverse 2 motion forecasting validation set.
I compare graph patterns with keyword search, sentence embeddings, a mix of all three, and plain SQL.

Measured on a 4-CPU GitHub Actions runner (Intel Xeon 6975P-C), no GPU.

## Results

Eight searches such as "a car moves in front of the ego from the side and then slows down hard". Average over the eight, top 5 results:

| Method | P@5 | MRR | nDCG@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| SQL on per-scene statistics | 0.125 | 0.285 | 0.135 | 0.27 | 0.39 |
| BM25 on descriptions | 0.300 | 0.469 | 0.348 | 3.74 | 4.80 |
| MiniLM embeddings | 0.425 | 0.625 | 0.486 | 6.49 | 7.56 |
| Graph pattern | **0.725** | **0.917** | **0.808** | 0.12 | 0.36 |
| Hybrid (BM25 + MiniLM + graph) | 0.600 | 0.854 | 0.700 | 10.92 | 12.59 |

- The graph wins where order or identity matters. For "cuts in, then the same car brakes" it scores 0.6 and both text searches score 0.
- Mixing in the text searches made the graph worse on average, not better.
- None of 15 random scenes matched any of the eight searches.

The comparison favours the graph: it gets a pattern I wrote for each search, while the text searches get only the sentence.

**Are the events right?** I drew 10 random events of each of five types and checked them against plots:

| Event | Correct |
|---|---|
| A person or bike crosses | 10/10 |
| The car ahead brakes | 9/10 |
| Oncoming traffic at a left turn | 6/10 |
| A car cuts in | 4/10 |
| Near miss | 3/10 |

Most false cut-ins are the ego changing lane or joining a road behind another car. Most false near misses are parked or oncoming cars on a bend.

**Size.** 8.4M track points became 300,207 nodes and 222,979 edges in 339 s with Spark (24,678 rows/s).

All numbers are in [`results/av2`](results/av2).

## How it works

1. `skg/logs/av2.py` downloads the scenarios and puts every road user on a lane.
2. `skg/extract/events.py` measures everyone along the path the ego drove and writes events with start and end times.
3. `skg/graph` keeps the graph in memory. Edges also store when they were added or withdrawn, so I can ask what the graph said at an earlier time.
4. `skg/retrieval` runs the searches and mixes them with reciprocal rank fusion.

Speeds in the raw files fall to zero at both ends of a track. That gave me 1,502 stops, most of them false. Dropping half a second from each end left 608.

## What is checked and what is not

Checked:
- 274 relevance judgements covering 147 scenes, and 50 events. An AI model made them by looking at top-down plots. No person has checked them.
- Every top-5 result of every method was judged, so no score rests on an unseen scene.
- The first plots showed 28 m ahead. Most scenes judged "no" were looked at again with 60 m, which turned seven into "yes".

Not checked:
- Recall. I don't know how many matching scenes the searches missed.
- Neo4j or any other graph database. Only the in-memory store exists.
- The C++ geometry module in `cpp/`. The pipeline doesn't use it.

## Run it

Python 3.11 and Java 17.

```bash
pip install -e ".[dev,text,plots]"
make test
make av2      # download 4,000 scenarios and build the graph
make bench    # run the searches
python scripts/score_av2.py
python scripts/plot_scenes.py out.png --ahead=60 <scenario_id>
```

`make smoke` runs the pipeline on generated scenes. Those are only for testing.

## Limitations

- Eight searches is a small set, and I wrote both the searches and the event rules.
- The text searches read descriptions generated from the same events, so a wrong event hurts every method except SQL.
- SQL only sees one row of statistics per scene.
- Two patterns match fewer than 10 of the 4,000 scenes.
- Argoverse 2 is CC BY-NC-SA 4.0. I don't include its tracks, maps or plots here.
- Benchmark numbers in earlier versions of this README came from generated scenes and should be ignored.

## What I learned

- TODO
- TODO
- TODO

## License

MIT
