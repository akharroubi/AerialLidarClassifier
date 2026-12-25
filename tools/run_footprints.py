"""Starts the engine of Building footprints (tools/footprints).

    python run_footprints.py extract INPUT.laz -o OUT_FOLDER ...   (the commands of footprints/cli.py)

``python -m footprints.cli`` looks for modules in the working folder first.
Started as a file, Python looks in the folder of this file instead: nothing
that lies in a folder of data is ever taken for a part of the program.
"""
import sys

if __name__ == "__main__":
    from footprints.cli import main
    sys.exit(main())
