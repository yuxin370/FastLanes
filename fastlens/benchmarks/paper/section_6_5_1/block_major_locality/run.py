"""Plot the retained pre-release Block-major/Image-major locality measurements."""
from fastlens.benchmarks.paper.common import parser, plot


def main():
    p = parser(__doc__, "section_6_5_1/block_major_locality", actions=("plot",))
    p.set_defaults(action="plot")
    args = p.parse_args()
    plot(args, "plot_locality.py")


if __name__ == "__main__":
    main()
