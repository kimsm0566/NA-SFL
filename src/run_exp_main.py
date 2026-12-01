"""Single entrypoint for NA-SFL training and explicit CPU timing simulation."""
import sys


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == 'simulate':
        from simulation.cli import main as simulate
        return simulate(arguments[1:])
    if arguments and arguments[0] == 'four-methods':
        from utils.four_methods_experiment import main as compare_four
        return compare_four(arguments[1:])
    from mpi4py import MPI
    from utils.option import parse_args
    args = parse_args(argv)
    from utils.na_sfl_run import run_na_sfl
    _, path = run_na_sfl(args, MPI.COMM_WORLD)
    print(path, flush=True)


if __name__ == '__main__':
    main()
