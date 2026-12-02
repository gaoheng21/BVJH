"""Stage 01 retrieval entrypoint. Implementation: interactionprism.core.retrieval."""
from interactionprism.core import retrieval

if __name__ == '__main__':
    retrieval.run(retrieval.parser().parse_args())
