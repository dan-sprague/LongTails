#!/bin/bash
# Fetch promoter sequences (-2kb to +500bp from TSS) for CHARM off-targets
# Uses Ensembl REST API to look up by gene symbol

GENES_FILE="benchmark/charm_offtargets_genes.txt"
OUTFASTA="benchmark/charm_promoters.fa"

> "$OUTFASTA"

while read gene; do
    [ -z "$gene" ] && continue
    # Look up Ensembl ID from symbol
    resp=$(curl -s "https://rest.ensembl.org/lookup/symbol/homo_sapiens/${gene}?expand=0" -H "Content-type:application/json")
    ensid=$(echo "$resp" | python3 -c "import sys,json; print(json.load(sys.stdin).get('id',''))" 2>/dev/null)

    if [ -z "$ensid" ]; then
        echo "WARN: Could not find $gene" >&2
        continue
    fi

    # Fetch sequence: 2kb upstream + 500bp downstream of gene start
    seq_resp=$(curl -s "https://rest.ensembl.org/sequence/id/${ensid}?type=genomic;expand_5prime=2000;expand_3prime=0" -H "Content-type:application/json")
    seq=$(echo "$seq_resp" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('seq','')[:2500])" 2>/dev/null)

    if [ -n "$seq" ] && [ ${#seq} -gt 100 ]; then
        echo ">${gene}" >> "$OUTFASTA"
        echo "$seq" | fold -w 80 >> "$OUTFASTA"
        echo "OK: $gene ($ensid) ${#seq}bp" >&2
    else
        echo "WARN: No sequence for $gene" >&2
    fi

    sleep 0.2  # rate limit
done < "$GENES_FILE"

echo "Saved: $OUTFASTA" >&2
grep -c "^>" "$OUTFASTA"
