from .base import Task
from .samurai_sudoku import SamuraiSudoku, SamuraiSudokuInstance
from .sudoku import Sudoku, SudokuInstance

TASKS: dict[str, Task] = {t.name: t for t in (Sudoku(), SamuraiSudoku(9), SamuraiSudoku(16))}

__all__ = [
    "TASKS",
    "SamuraiSudoku",
    "SamuraiSudokuInstance",
    "Sudoku",
    "SudokuInstance",
    "Task",
]
