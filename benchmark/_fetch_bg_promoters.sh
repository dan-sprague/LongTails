#!/bin/bash
GENES_FILE="benchmark/background_genes.txt"
OUTFASTA="benchmark/background_promoters.fa"

> "$OUTFASTA"
ok=0; fail=0; total=$(wc -l < "$GENES_FILE")

while read gene; do
    [ -z "$gene" ] && continue
    resp=$(curl -s "https://rest.ensembl.org/lookup/symbol/homo_sapiens/${gene}?expand=0" -H "Content-type:application/json")
    ensid=$(echo "$resp" | python3 -c "import sys,json; print(json.load(sys.stdin).get('id',''))" 2>/dev/null)

    if [ -z "$ensid" ]; then
        fail=$((fail+1))
        continue
    fi

    seq_resp=$(curl -s "https://rest.ensembl.org/sequence/id/${ensid}?type=genomic;expand_5prime=2000;expand_3prime=0" -H "Content-type:application/json")
    seq=$(echo "$seq_resp" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('seq','')[:2500])" 2>/dev/null)

    if [ -n "$seq" ] && [ ${#seq} -gt 100 ]; then
        echo ">${gene}" >> "$OUTFASTA"
        echo "$seq" | fold -w 80 >> "$OUTFASTA"
        ok=$((ok+1))
    else
        fail=$((fail+1))
    fi

    # Print progress every 50
    if [ $(( (ok + fail) % 50 )) -eq 0 ]; then
        echo "Progress: $((ok+fail))/$total (ok=$ok, fail=$fail)" >&2
    fi

    sleep 0.1
done < "$GENES_FILE"

echo "Done: $ok sequences fetched, $fail failed" >&2
grep -c "^>" "$OUTFASTA"
