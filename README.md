Using GPT 2 to find capital of france.
- one forward pass
- a generation loop
- KV cache
- made it 3.6 times faster

TODO: 
- sampling and quantisation
- stop sequences (GPT-2 was never trained on conversations, so it rarely picks that token after an answer. It just keeps writing, which is why we needed the newline as a backup.)
