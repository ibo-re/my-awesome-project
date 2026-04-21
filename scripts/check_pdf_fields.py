#!/usr/bin/env python3
"""
Check if PDF has fillable form fields
"""

from pypdf import PdfReader

pdf_path = "/home/ubuntu/neuron-analysis/tuh_eeg.pdf"
reader = PdfReader(pdf_path)

print("Checking PDF for form fields...")
print("=" * 70)

for page_num, page in enumerate(reader.pages):
    print(f"\nPage {page_num + 1}:")

    if "/Annots" in page:
        annotations = page["/Annots"]
        print(f"  Found {len(annotations)} annotations/fields")

        for i, annot in enumerate(annotations):
            annot_obj = annot.get_object()
            if "/T" in annot_obj:  # Field name
                field_name = annot_obj["/T"]
                field_type = annot_obj.get("/FT", "Unknown")
                print(f"  Field {i+1}: {field_name} (Type: {field_type})")
    else:
        print("  No form fields found on this page")

print("\n" + "=" * 70)
print("\nConclusion:")
print("If no fields found, we need to overlay text at specific coordinates.")
print("Let me create an interactive coordinate finder...")
