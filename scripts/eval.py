"""Run:  python -m scripts.eval path/to/Sound.pdf [words per chunk]   (server not required)"""
import sys, json, numpy as np
from app import extract, chunker, llm, rag, images, config as C
pdf = sys.argv[1]
size = int(sys.argv[2]) if len(sys.argv) > 2 else 140
pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages, target_words=size)
vecs = np.vstack(
    [
        llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)
items = images.load_images()
iv = images.build_image_index(items)
ok_ans = ok_img = found = 0
inside, outside = [], []  # best chunk score of each question
gold = json.load(open("tests/golden.json", encoding="utf-8"))
print(f"{'question':55} top  grounded image")
for g in gold:
    r = rag.answer(g["q"], chunks, vecs)
    img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
    iid = img["id"] if img else None
    words = [w.lower() for w in g.get("expect_words", [])]
    if g.get("expect_refusal"):
        a_ok = not r["grounded"]
        outside.append(r["top_score"])
    else:
        # right only if it answered AND every expected word is in the answer
        a_ok = r["grounded"] and all(w in r["answer"].lower() for w in words)
        inside.append(r["top_score"])
        texts = [chunks[i]["text"].lower() for i, s in r["hits"]]
        found += any(all(w in t for w in words) for t in texts)
    i_ok = iid == g["expect_image"]
    ok_ans += a_ok
    ok_img += i_ok
    score = f"{img['score']:.2f}" if img else "    "
    wrong = " and ".join(n for n, ok in (("answer", a_ok), ("picture", i_ok)) if not ok)
    print(
        f"{g['q'][:54]:55} {r['top_score']:.2f} {str(r['grounded']):8} {str(iid):7} {score}  {'CHECK ' + wrong if wrong else 'OK'}"
    )
print(f"answers {ok_ans}/{len(gold)}   pictures {ok_img}/{len(gold)}")
print(f"{len(chunks)} chunks, right text in the top {C.TOP_K} for {found}/{len(inside)}")
print(f"lowest in-chapter score {min(inside):.2f}, highest off-topic score {max(outside):.2f}")
