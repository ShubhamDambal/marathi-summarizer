import inspect
import transformers
from transformers import Seq2SeqTrainingArguments

print("\nPython version:", __import__("sys").version.split()[0])
print("Transformers version:", transformers.__version__)

print("\nSeq2SeqTrainingArguments.__init__ SIGNATURE:")
print(inspect.signature(Seq2SeqTrainingArguments.__init__))

doc = Seq2SeqTrainingArguments.__doc__
print("\n--- First 20 lines of docstring ---")
if doc:
    print("\n".join(doc.splitlines()[:20]))
else:
    print("No docstring available.")
