"""Tiny built-in fallback corpus, used only if data/corpus.txt is missing and
cannot be downloaded (e.g. no internet). It is far too small for good results
but keeps the whole pipeline runnable."""

SAMPLE_TEXT = """
the quick brown fox jumps over the lazy dog. the dog barks at the fox and the fox runs away.
a transformer is a neural network that uses attention to read a sentence. attention lets every word look at the other words.
the model reads the words and predicts the next word. the next word depends on the words that came before it.
machine learning models learn patterns from data. the more data the model sees, the better it learns.
the king said to the queen, we must go to the castle before the night falls. the queen said, we will go at dawn.
the sun rises in the east and sets in the west. the moon shines at night and the stars shine with it.
a small model can learn simple patterns. a large model can learn complex patterns.
the student reads the book and learns a new idea. the teacher explains the idea and the student asks a question.
""" * 40
