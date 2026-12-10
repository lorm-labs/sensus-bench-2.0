"""Training entry point of the SENSUS Bench 2.0 fine-tuned Qwen3 rows: `mlx_lm lora` with corrections to which tokens are trained.

    python3 lm_trainer_mlx.py --check-rows MODEL_DIR train.jsonl val.jsonl       try every row before a job starts (exit 3 when a row is refused)
    python3 lm_trainer_mlx.py <the arguments of `mlx_lm lora`>                    train (the arguments of the recorded runs are in recipe.json)

The corrections depend on mlx-lm internals, so this refuses any version but the locked one (0.32.2; see environment.json).

1. The chat template writes an empty think block into every assistant turn. mlx-lm renders the prompt without `enable_thinking`, so those 4 tokens would
   be trained and the model would learn to skip thinking. Here the prompt is rendered with `enable_thinking=False`, as evaluation and inference do, so
   the block is prompt and carries no loss. Evaluation prompts equal the training prefix.
   The whole row is rendered with `enable_thinking=False` too. Qwen3's template ignores the flag for a finished conversation, so its rows render the same
   either way. Qwen3.8's template adds a reasoning-effort instruction to the system turn unless thinking is off.
2. The template ends a row with a newline after `<|im_end|>`. Generation stops at `<|im_end|>`, so the newline is never reached at inference. It is
   removed from each row, and training ends at `<|im_end|>`.
3. `default_loss` counts steps up to and including a row's length. That step's target is the padding after the last token, so each row would also train
   token id 0 there. One is subtracted.

A row that would train anything else is refused. It also refuses control tokens in any message, replies with no visible text, rows the template itself
refuses, NUL bytes, text that is not valid Unicode and rows nested too deeply to parse. Refusals name a row number, never its text.

This file is the trainer of the recorded runs. It makes no network call: it reads
a local model folder and local JSONL files and calls `mlx_lm lora`'s own main after patching. Imports are the standard library at module level and MLX
inside `main` and `check_rows_main` only.
"""
import functools
import json
from pathlib import Path
import sys
import unicodedata

MLX_LM_VERSION = '0.32.2'
# The cap on a rendered row, in tokens, passed to mlx-lm as --max-seq-length. The recipe records no other maximum.
MAX_SEQ_LENGTH = 2048
END = '<|im_end|>'
SPLITS = ('train.jsonl', 'valid.jsonl')
# These decide how a row renders, so a tokenization review is bound to their versions.
RENDERING_DEPENDENCIES = ('transformers', 'tokenizers', 'jinja2', 'mlx-lm')
EXIT_ROW_REFUSED = 3
EXIT_NO_MLX = 4


# Letters and a symbol that fonts draw as empty space: Hangul fillers and the blank braille pattern.
INVISIBLE_GRAPHICS = frozenset('\u115f\u1160\u3164\uffa0\u2800')


def blank(text):
    """True if the text shows nothing: no letter, number, punctuation or symbol except the fillers above.

    So whitespace, format characters such as U+200B, controls, marks with nothing to attach to,
    variation selectors, private-use and unassigned code points all count as nothing."""
    return not any(unicodedata.category(ch)[0] in 'LNPS' and ch not in INVISIBLE_GRAPHICS for ch in text)


def text_problem(text):
    """Why this message text cannot be rendered faithfully, or None. Never quotes the text."""
    if '\x00' in text:
        return 'NUL byte in message text'
    try:
        text.encode('utf-8')
    except UnicodeEncodeError:
        return 'message text is not valid Unicode'
    return None


def render(tokenizer, messages, **options):
    """Token ids from the chat template. A template that raises, such as Qwen3.8's for a system
    message that is not first, refuses the row here, so the refusal carries a row number."""
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, return_dict=False, **options)
    except Exception:
        raise ValueError('the template refused the row') from None


def process_row(tokenizer, messages):
    """Return (tokens through <|im_end|>, offset of the reply), or raise if the row cannot train as written."""
    if messages[-1].get('role') != 'assistant':
        raise ValueError('the last message must be the assistant reply')
    tokens = render(tokenizer, messages)
    if len(tokens) > MAX_SEQ_LENGTH:
        raise ValueError(f'row has {len(tokens)} tokens, over the {MAX_SEQ_LENGTH} cap')
    prompt = render(tokenizer, messages[:-1], add_generation_prompt=True)
    # A row with real reasoning in its reply fails here rather than training on a shifted mask.
    if tokens[:len(prompt)] != prompt or len(tokens) <= len(prompt):
        raise ValueError('rendered prompt is not a prefix of the rendered row')
    if tokenizer.decode(tokens[-2:]) != END + '\n':
        raise ValueError('rendered row does not end with the end token and a newline')
    reply = tokens[len(prompt):-2]
    if not reply:
        raise ValueError('reply renders to no tokens')
    if tokenizer.decode(reply) != messages[-1]['content']:
        raise ValueError('the template changed the reply text')
    return tokens[:-1], len(prompt)


def check_rows(tokenizer, rows):
    """Try every row and refuse stray control tokens. Return (row count, longest rendered length)."""
    decoder = tokenizer.added_tokens_decoder
    added, control = set(decoder), [str(token) for token in decoder.values()]
    turn = tokenizer.convert_tokens_to_ids('<|im_start|>')
    count, longest = 0, 0
    for count, messages in enumerate(rows, 1):
        try:
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and isinstance(m.get('content'), str) for m in messages):
                raise ValueError('row is not a list of chat messages')
            problem = next(filter(None, (text_problem(m['content']) for m in messages)), None)
            if problem:
                raise ValueError(problem)
            if any(token in m['content'] for m in messages for token in control):
                raise ValueError('control token in message text')
            if blank(messages[-1]['content']):
                raise ValueError('reply shows no text')
            tokens, offset = process_row(tokenizer, messages)
            if added & set(tokens[offset:-1]):
                raise ValueError('control token inside the reply')
            if tokens.count(turn) != len(messages):
                raise ValueError('rendered turns differ from the messages')
        except ValueError as exc:
            raise ValueError(f'row {count}: {exc}') from None
        longest = max(longest, len(tokens) + 1)
    return count, longest


def _messages(lines):
    for line in lines:
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            yield None
        else:
            yield row.get('messages') if isinstance(row, dict) else None


def check_files(tokenizer, paths):
    """Check whole files of chat rows; training splits and held-out files alike."""
    rows, longest = {}, 0
    for path in map(Path, paths):
        with path.open() as f:
            try:
                rows[path.name], length = check_rows(tokenizer, _messages(f))
            except ValueError as exc:
                raise ValueError(f'{path.name} {exc}') from None
        longest = max(longest, length)
    return {'rows': rows, 'max_tokens': longest}


def install(mx, lora, datasets, trainer):
    """Apply the corrections to the imported mlx-lm modules."""
    def process(self, row):
        if not self.mask_prompt:
            raise ValueError('training requires --mask-prompt')
        return process_row(self.tokenizer, row[self.chat_key])

    def loss(model, batch, lengths):
        return trainer.default_loss(model, batch, lengths - mx.array([0, 1]))

    datasets.ChatDataset.process = process
    lora.train = functools.partial(trainer.train, loss=loss)
    lora.evaluate = functools.partial(trainer.evaluate, loss=loss)


def require_locked_version(mlx_lm):
    if mlx_lm.__version__ != MLX_LM_VERSION:
        sys.exit(f'lm_trainer_mlx.py depends on mlx-lm {MLX_LM_VERSION} internals; found {mlx_lm.__version__}')


def check_rows_main(model, paths):
    from importlib import metadata
    try:
        from mlx_lm.utils import load_tokenizer
    except ImportError as exc:
        print(f'MLX and its tokenizer libraries are required: {exc}', file=sys.stderr)
        sys.exit(EXIT_NO_MLX)
    try:
        result = check_files(load_tokenizer(Path(model)), paths)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(EXIT_ROW_REFUSED)
    result['versions'] = {name: metadata.version(name) for name in RENDERING_DEPENDENCIES}
    print(json.dumps(result))


def main():
    try:
        import mlx_lm
    except ImportError as exc:
        print(f'MLX is required: {exc}', file=sys.stderr)
        sys.exit(EXIT_NO_MLX)
    require_locked_version(mlx_lm)
    if sys.argv[1:2] == ['--check-rows']:
        check_rows_main(sys.argv[2], sys.argv[3:])
        return
    import mlx.core as mx
    from mlx_lm import lora
    from mlx_lm.tuner import datasets, trainer
    install(mx, lora, datasets, trainer)
    lora.main()


if __name__ == '__main__':
    main()
