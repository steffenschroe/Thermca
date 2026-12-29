from pathlib import Path
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

project = 'Thermca'
author = 'Steffen Schroeder'
copyright = f'2024, {author}'
with (project_root / 'pyproject.toml').open('rb') as config_file:
    release = version = tomllib.load(config_file)['project']['version']

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'nbsphinx',
    'IPython.sphinxext.ipython_console_highlighting',
]
exclude_patterns = ['_build', '**.ipynb_checkpoints']

# Regenerate outputs even when only some cells have saved results.
nbsphinx_execute = 'always'
nbsphinx_kernel_name = 'python3'
nbsphinx_timeout = 900  # Seconds per cell, including the optional parameter fit

autoclass_content = 'both'
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
autodoc_typehints_description_target = 'documented_params'
autodoc_type_aliases = {'FEPartBody': 'thermca.FEPartBody'}

# These dependency and implementation types have no reference pages.
nitpick_ignore = [
    ('py:class', name)
    for name in (
        'numpy.ndarray',
        'pandas.DataFrame',
        'pv.Plotter',
        'FEPartSurf',
        'LPPartSurf',
        'FluxFunc',
        'HeatFunc',
        'Material',
        'NetElement',
        'thermca._fem._fe_part.FEPartSurf',
        'thermca._lpm._asm.BodyFace',
        'thermca._lpm._lp_part.LPPartSurf',
        'thermca.lib.radiation._ScalarOrArray',
    )
]

html_theme = 'furo'
html_logo = 'symbol.svg'
html_theme_options = {
    'light_css_variables': {
        'color-brand-primary': '#82007D',
        'color-brand-content': '#82007D',
        'color-background-secondary': '#FBF6FB',
        'color-sidebar-item-background--hover': '#F2E2F1',
    },
    'dark_css_variables': {
        'color-brand-primary': '#F19BEA',
        'color-brand-content': '#F19BEA',
        'color-background-secondary': '#241D25',
        'color-sidebar-item-background--hover': '#38273A',
    },
}
