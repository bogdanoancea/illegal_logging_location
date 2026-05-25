# Step 1 — already done
python extract_location_year.py --input proteste.xlsx

# Step 2 — produces nlp_results.csv with both gazetteer + rule-NLP columns
python extract_location_nlp.py \
    --input protests_with_location.csv \
    --outdir output_nlp

# Step 3 — feed step 2 output for full three-way comparison
python extract_location_ner.py \
    --input output_nlp/nlp_results.csv \
    --outdir output_ner