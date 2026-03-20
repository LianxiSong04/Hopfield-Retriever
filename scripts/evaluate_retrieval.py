from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hopfield_rag.chunking import load_text_documents
from hopfield_rag.index import RagIndex


@dataclass
class RetrievalPrompt:
    name: str
    question: str
    category: str


def build_question_set() -> list[RetrievalPrompt]:
    in_domain = [
        RetrievalPrompt(name="genevese_origin", question="Where does Victor say he is from by birth?", category="in-domain"),
        RetrievalPrompt(name="family_distinction", question="How does Victor describe his family's status in Geneva?", category="in-domain"),
        RetrievalPrompt(name="beaufort_pride", question="What trait made Beaufort unable to bear living in poverty?", category="in-domain"),
        RetrievalPrompt(name="beaufort_refuge", question="To what town did Beaufort retreat with his daughter?", category="in-domain"),
        RetrievalPrompt(name="reuss_street", question="Where was Beaufort's house located when Victor's father found him?", category="in-domain"),
        RetrievalPrompt(name="caroline_support_work", question="What kind of manual work did Caroline do to survive?", category="in-domain"),
        RetrievalPrompt(name="beaufort_death_scene", question="How is Beaufort's death described?", category="in-domain"),
        RetrievalPrompt(name="protecting_spirit", question="How does Victor describe his father's intervention for Caroline?", category="in-domain"),
        RetrievalPrompt(name="caroline_marriage", question="What happened two years after Beaufort's death?", category="in-domain"),
        RetrievalPrompt(name="parents_age_gap", question="How does Victor characterize the age difference of his parents?", category="in-domain"),
        RetrievalPrompt(name="italy_restorative_tour", question="What destination is described as restorative for Victor's mother?", category="in-domain"),
        RetrievalPrompt(name="victor_birthplace", question="Where was Victor born?", category="in-domain"),
        RetrievalPrompt(name="only_child_phase", question="How long was Victor his parents' only child?", category="in-domain"),
        RetrievalPrompt(name="lake_como_visit", question="What lake is mentioned during the family's excursion?", category="in-domain"),
        RetrievalPrompt(name="elizabeth_background", question="What is Elizabeth Lavenza's parentage according to the peasant woman?", category="in-domain"),
        RetrievalPrompt(name="austrian_repression", question="What uncertainty is mentioned about Elizabeth's father after political struggle?", category="in-domain"),
        RetrievalPrompt(name="elizabeth_adoption", question="How is Elizabeth's adoption into Victor's household described?", category="in-domain"),
        RetrievalPrompt(name="pretty_present", question="What playful line does Victor's mother say before presenting Elizabeth?", category="in-domain"),
        RetrievalPrompt(name="companionship_harmony", question="What phrase summarizes Victor and Elizabeth's childhood relationship?", category="in-domain"),
        RetrievalPrompt(name="thirst_for_knowledge", question="What desire does Victor say defined him early?", category="in-domain"),
        RetrievalPrompt(name="investigate_causes", question="How does Victor contrast his own curiosity with Elizabeth's contemplation?", category="in-domain"),
        RetrievalPrompt(name="belrive_residence", question="Where was the family's country residence near Geneva?", category="in-domain"),
        RetrievalPrompt(name="clerval_identity", question="Who is Henry Clerval in relation to Victor?", category="in-domain"),
        RetrievalPrompt(name="clerval_interests", question="What genres did Clerval love to read?", category="in-domain"),
        RetrievalPrompt(name="heroic_playacting", question="What legendary cycle is mentioned in Clerval's play-acting interests?", category="in-domain"),
        RetrievalPrompt(name="parents_kindness", question="How does Victor describe his parents' style of authority?", category="in-domain"),
        RetrievalPrompt(name="violent_temper", question="How does Victor describe his own temperament in youth?", category="in-domain"),
        RetrievalPrompt(name="preferred_study", question="What broad subject does Victor say he most wanted to learn?", category="in-domain"),
        RetrievalPrompt(name="clerval_moral_focus", question="What did Clerval focus on instead of physical secrets?", category="in-domain"),
        RetrievalPrompt(name="elizabeth_influence", question="What metaphor is used for Elizabeth's role in the household?", category="in-domain"),
        RetrievalPrompt(name="childhood_vs_misfortune", question="How does Victor contrast his childhood memories with later life?", category="in-domain"),
        RetrievalPrompt(name="mountain_river_metaphor", question="What metaphor does Victor use for the origin of his ruling passion?", category="in-domain"),
        RetrievalPrompt(name="natural_philosophy_fate", question="What does Victor say regulated his fate?", category="in-domain"),
        RetrievalPrompt(name="thonon_trip", question="Where was Victor when he discovered Agrippa's work?", category="in-domain"),
        RetrievalPrompt(name="agrippa_discovery", question="Which author's book did Victor find at the inn?", category="in-domain"),
    ]

    ood = [
        RetrievalPrompt(name="ood_sql", question="How does SQL query optimization use B-trees?", category="ood"),
        RetrievalPrompt(name="ood_hydroponics", question="What is the best fertilizer schedule for hydroponic strawberries?", category="ood"),
        RetrievalPrompt(name="ood_motorcycle", question="How should I tune carburetors on a vintage motorcycle engine?", category="ood"),
        RetrievalPrompt(name="ood_football", question="What are the latest transfer rumors in European football this week?", category="ood"),
        RetrievalPrompt(name="ood_law", question="How do I prepare for a constitutional law bar exam essay section?", category="ood"),
    ]

    return in_domain + ood


def run_eval(
    input_path: str,
    index_path: str,
    top_k: int,
    chunk_size: int,
    overlap: int,
    beta: float,
    output_file: str | None,
) -> int:
    docs = load_text_documents([input_path])
    index = RagIndex.build(
        documents=docs,
        chunk_size=chunk_size,
        overlap=overlap,
        beta=beta,
    )
    index.save(index_path)

    prompts = build_question_set()
    print(f"=== Retrieval Dump ({len(prompts)} questions) ===")
    jsonl_records: list[dict] = []

    for i, prompt in enumerate(prompts, start=1):
        print(f"\n[{i}] {prompt.name} ({prompt.category})")
        print(f"Question: {prompt.question}")
        retrieved = index.retrieve(prompt.question, top_k=top_k)
        fragments: list[dict] = []

        for rank, (chunk, result) in enumerate(retrieved, start=1):
            print(
                f"\n  -> Fragment {rank} | score={result.score:.4f} | "
                f"doc={chunk.doc_id} | chunk_id={chunk.chunk_id}"
            )
            print(f"  {chunk.text}")

            fragments.append(
                {
                    "rank": rank,
                    "score": result.score,
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                }
            )

        jsonl_records.append(
            {
                "index": i,
                "name": prompt.name,
                "category": prompt.category,
                "question": prompt.question,
                "top_k": top_k,
                "fragments": fragments,
            }
        )

    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for record in jsonl_records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"\nWrote JSONL retrieval dump to: {output_path}")

        txt_path = output_path.with_suffix(".txt")
        txt_lines: list[str] = [f"=== Retrieval Dump ({len(jsonl_records)} questions) ===", ""]
        for row in jsonl_records:
            txt_lines.append(f"[{row['index']}] {row['name']} ({row['category']})")
            txt_lines.append(f"Question: {row['question']}")
            for frag in row["fragments"]:
                txt_lines.append(
                    "  -> Fragment "
                    f"{frag['rank']} | score={float(frag['score']):.4f} | "
                    f"doc={frag['doc_id']} | chunk_id={frag['chunk_id']}"
                )
                txt_lines.append(f"  {frag['text']}")
            txt_lines.append("")

        txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
        print(f"Wrote TXT retrieval dump to: {txt_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval quality for the Modern Hopfield RAG index"
    )
    parser.add_argument("--input", required=True, help="Path to input text or markdown file")
    parser.add_argument("--index-path", default=".rag/eval_index.pkl")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional path to write JSONL retrieval dump (one question per line)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    code = run_eval(
        input_path=args.input,
        index_path=args.index_path,
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        beta=args.beta,
        output_file=args.output_file,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
