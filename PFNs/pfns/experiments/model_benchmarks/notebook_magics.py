"""Notebook extension, loaded with %load_ext."""


def load_ipython_extension(ipython):
    def run_if(line, cell):
        """Run the cell only if the expression after %%run_if is true."""
        if ipython.ev(line):
            ipython.run_cell(cell).raise_error()
        else:
            print(f"Skipped this cell. It needs: {line}")

    ipython.register_magic_function(run_if, "cell")
