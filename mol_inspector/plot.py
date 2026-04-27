"""
plot methods
"""

import warnings
import pandas as pd
import numpy as np
from collections import defaultdict
import seaborn as sns
import matplotlib.pyplot as plt
from IPython.display import SVG
from typing import Union, Optional
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import AllChem, Draw, rdMolDescriptors, rdFingerprintGenerator


class Plots:
    def __init__(self, shap_values, train_feats: Union[np.ndarray, pd.DataFrame],
                 test_feats: Union[np.ndarray, pd.DataFrame]):
        """
        Initialize the Plots object. This requires three arguments.
        :param shap_values:
            Input calculated SHAP values.
        :param train_feats:
        :param test_feats:
        """
        self.shap_values = shap_values
        self.train_feats = train_feats
        self.test_feats = test_feats
        self.dim_greater_than_2 = False

    def summary_plot(self, max_display: int = 20, palette: Union[str, list] = ["cadetblue", "indianred"],
                     alpha: float = 0.6, size: int = 4, jitter: float = 0.2, figsize: tuple = (8, 8),
                     savefig: str = None, **kwargs):
        """
        Generate a summary plot of the mean SHAP value for the model output.
        :param max_display: int
            Set the number of features to display. Features are ordered by SHAP value from most to least impactful.
        :param palette: str
            Set the color palette to use. Only color palettes available in seaborn are supported.
        :param alpha: float
            Set transparency of the plot.
        :param size: float
            set the size of the plot points.
        :param jitter: float
            set the amount of jitter.
        :param figsize: tuple
            Set the figure size of the plot.
        :param savefig: str
            Set the save path to save the image.
        :param kwargs:
            Additional seaborn plot options
        :return:
        """
        # process dataset
        combined, feat_order = self._process_shap_values(shap_type="value")

        # plot
        fig, ax = plt.subplots(figsize=figsize)
        plt.grid(False)
        ax = sns.stripplot(data=combined, x="SHAP value", y="Feature", hue='Feature value',
                           order=feat_order[:max_display], palette=palette, dodge=False, alpha=alpha, size=size,
                           jitter=jitter, **kwargs)

        # set colorbar
        self._set_colorbar(ax, combined, palette)

        # plot features
        plt.axvline(0.0, color='gray', linewidth=1, linestyle='--')  # line
        plt.title("SHAP Summary", fontsize=16)
        plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=13, labelpad=10)
        plt.ylabel("Features", fontsize=13, labelpad=10)
        # plt.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()
        if savefig:
            plt.savefig(savefig, dpi=300)
        plt.close()

    def bar(self, mol_idx: int = None, max_display: int = 10,
            color: Union[str, list[str]] = ["cadetblue", "indianred"], label: bool = True, figsize: tuple = (8, 8),
            savefig: str = None, **kwargs):
        """
        Generate a bar plot of the mean SHAP values for the models. Data will be argued from largest to lowest, with
        the top 10 features shown by default.
        :param mol_idx: int
            The index to view SHAP values for a specific query from the test set.
        :param max_display: int
            Set the number of features to be shown on the plot.
        :param color: str
            Set the color of the bar plot. Color can be given as a name or a hex color code.
        :param label: bool
            Annotate the plot with the mean SHAP value.
        :param figsize: tuple
            Set the figure size of the plot.
        :param savefig: str
            Set the save path for the figure.
        :param kwargs:
            Additional kwargs for seaborn plots.
        :return:
        """

        # initiate plot
        fig, ax = plt.subplots(figsize=figsize)
        plt.grid(False)

        # process dataset and plot
        if mol_idx is not None:
            combined, feat_order = self._process_shap_values(shap_type="value", index=mol_idx)
            # get top features
            top_features = feat_order[:max_display]
            combined = combined[combined["Feature"].isin(top_features)].copy()
            # sort by top features
            combined["Feature"] = pd.Categorical(combined["Feature"], categories=top_features, ordered=True)
            plot_data = combined.sort_values("Feature")

            # todo review code from lines 119 to 165
            if not isinstance(color, list) or len(color) < 2:
                raise ValueError("Must provide a list of colors or a list of two colors!")

            # Use matplotlib barh for precise control (mimics SHAP package behavior)
            features = plot_data[plot_data.columns[0]].tolist()
            shap_values_list = plot_data[plot_data.columns[1]].tolist()

            # Create colors based on SHAP value sign
            bar_colors = [color[0] if v < 0 else color[1] for v in shap_values_list]

            # Draw horizontal bars using matplotlib (matches SHAP style)
            ax.barh(range(len(features)), shap_values_list, color=bar_colors, height=0.8)
            plt.axvline(0.0, color='gray', linewidth=1, linestyle='--')  # line

            # Set y-axis labels to feature names
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features)

            # Annotations are perfectly aligned since bar positions = enumerate indices
            label_list = []
            if label is True:
                for i, value in enumerate(shap_values_list):
                    plot_label = f"+{value:.3f}" if value > 0 else f"{value:.3f}"

                    # shift labels based on sign value
                    offset = 0.0001 * (1 if value >= 0 else -1)  # small shift
                    ha_alignment = 'left' if value >= 0 else 'right'

                    # bar position is exactly i, so annotation aligns perfectly
                    ax.text(value + offset, i, plot_label, va='center', ha=ha_alignment)
                    label_list.append(plot_label)

                # increase plot border
                if any("-" in x for x in label_list):
                    min_val = plot_data[plot_data.columns[1]].min()
                    max_val = plot_data[plot_data.columns[1]].max()
                    range_padding = 0.3 * max(abs(min_val), abs(max_val))
                    plt.xlim(min_val - range_padding if min_val < 0 else 0,
                             max_val + range_padding if max_val > 0 else 0)
                else:
                    max_val = plot_data[plot_data.columns[1]].max()
                    plt.xlim(0, max_val * 1.15)

            ax.set_title("SHAP Feature Importance", fontsize=16)
            ax.set_xlabel(plot_data.columns[1], fontsize=13, labelpad=10)
            ax.set_ylabel(plot_data.columns[0], fontsize=13, labelpad=10)

        else:
            combined = self._process_shap_values(shap_type="mean")
            plot_data = combined.head(max_display)
            # plot
            ax = sns.barplot(data=plot_data, x=plot_data.columns[1], y=plot_data.columns[0], color=color[0],
                             **kwargs)

            label_list = []
            if label is True:
                for i, (value, feature) in enumerate(
                        zip(plot_data[plot_data.columns[1]], plot_data[plot_data.columns[0]])):
                    plot_label = f"+{value:.3f}" if value > 0 else f"{value:.3f}"

                    # shift labels based on sign value
                    offset = 0.0001 * (1 if value >= 0 else -1)  # small shift
                    ha_alignment = 'left' if value >= 0 else 'right'

                    # set text
                    ax.text(value + offset, i, plot_label, va='center', ha=ha_alignment)
                    label_list.append(plot_label)

                # increase plot boarder
                if any("-" in x for x in label_list):
                    min_val = plot_data[plot_data.columns[1]].min()
                    max_val = plot_data[plot_data.columns[1]].max()
                    range_padding = 0.3 * max(abs(min_val), abs(max_val))
                    plt.xlim(min_val - range_padding if min_val < 0 else 0,
                             max_val + range_padding if max_val > 0 else 0)
                else:
                    # if all positive
                    max_val = plot_data[plot_data.columns[1]].max()
                    plt.xlim(0, max_val * 1.15)

            # Customize fonts
            ax.set_title("SHAP Feature Importance", fontsize=16)
            ax.set_xlabel(plot_data.columns[1], fontsize=13, labelpad=10)
            ax.set_ylabel(plot_data.columns[0], fontsize=13, labelpad=10)
        plt.tight_layout()
        plt.show()
        if savefig:
            plt.savefig(savefig, dpi=300)
        plt.close()

    def scatterplot(self, feature: str, colors: Union[str, list] = ["cadetblue", "indianred"], figsize: tuple = (8, 8),
                    savefig: str = None, **kwargs):

        shap_df = self._to_df(self.shap_values)  # SHAP values (DataFrame)
        data_df = self._to_df(self.shap_values, "data")  # Feature values (DataFrame)

        df = pd.DataFrame({
            "Feature value": data_df[feature],
            "SHAP value": shap_df[feature]
        })

        # plot
        fig, ax = plt.subplots(figsize=figsize)
        plt.grid(False)
        ax = sns.scatterplot(data=df, x="Feature value", y="SHAP value", hue="Feature value", palette=colors,
                             edgecolor=None, **kwargs)

        self._set_colorbar(ax, df, colors)

        plt.title(f"SHAP Values vs Input Value", fontsize=16)
        plt.xlabel(f"Input Value for {feature}", fontsize=13, labelpad=10)
        plt.ylabel(f"SHAP Value for {feature}", fontsize=13, labelpad=10)
        plt.show()
        if savefig:
            plt.savefig(savefig, dpi=300)
        plt.close()

    def _to_df(self, shap_values, shap_type: str = "values", index=None):
        """
        Support function to convert SHAP values into pd.DataFrame for plotting. Method is adapted from the method in
        inspector.py
        """
        # available SHAP value types
        value_types = {
            "values": shap_values.values,
            "data": shap_values.data,
        }

        # get column name and values
        names = self.train_feats.columns
        values = value_types.get(shap_type)

        # if SHAP values is not 2D due to classification labels
        if values.ndim == 3:
            values = values[:, :, 1]
            self.dim_greater_than_2 = True

        # slice values
        if index is not None:
            values = [values[index]]

        # convert to pd.DataFrame
        output = pd.DataFrame(values, columns=names)

        return output

    def _process_shap_values(self, shap_type='value', index=None):
        """support function to process shap_values into data for plotting."""
        # set SHAP and feature data
        if shap_type == 'value':
            shap_df = self._to_df(self.shap_values, index=index)
            train_feats_df = self._to_df(self.shap_values, shap_type="data")
            # melt and combine dfs for plotting
            shap_melt = shap_df.melt(var_name='Feature', value_name='SHAP value')
            train_melt = train_feats_df.melt(var_name='Feature', value_name='Feature value')
            combined = pd.concat([shap_melt, train_melt['Feature value']], axis=1)
            # sort by feature importance (mean |SHAP|)
            feat_order = shap_df.abs().mean().sort_values(ascending=False).index
            return combined, feat_order

        # get mean of SHAP values
        elif shap_type == 'mean':
            shap_values = self.shap_values.values
            feat_names = self.shap_values.feature_names

            # calculate mean
            if self.dim_greater_than_2:
                mean = np.abs(shap_values).mean(axis=(0, 2))
            else:
                mean = np.abs(shap_values).mean(axis=0)

            # generate df and sort values
            df = pd.DataFrame({"Feature": feat_names, "Mean(SHAP Value)": mean})
            df = df.sort_values(by="Mean(SHAP Value)", ascending=False)
            return df
        else:
            return None

    @staticmethod
    def _set_colorbar(ax, combined, palette):
        """support function to set the colorbar"""
        # color bar
        ax.get_legend().remove()
        # normalize feature value
        vmin = combined['Feature value'].min()
        vmax = combined['Feature value'].max()
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        # apply palette
        if isinstance(palette, list):
            cmap = LinearSegmentedColormap.from_list("custom_cmap", palette)
        else:
            # is a string is given
            cmap = palette
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])  # Required for matplotlib to render colorbar
        # add colorbar
        cbar = ax.figure.colorbar(sm, ax=ax, orientation='vertical', pad=0.02)
        # add low and high ticks
        cbar.set_ticks([vmin, vmax])
        cbar.set_ticklabels(['Low', 'High'])
        # cbar labelsize
        cbar.set_label("Feature Value", fontsize=13)
        cbar.ax.tick_params(labelsize=13)


class MolInspector(Plots):
    def __init__(self, smi: str = None, fp_type: str = "morgan", n_bits: int = 2048, radius: int = 2,
                 max_path: int = 7, chirality: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.smi = smi
        self.fp_type = fp_type
        self.n_bits = n_bits
        self.radius = radius
        self.max_path = max_path
        self.chirality = chirality

        # generate fp_dict for init smi
        if smi:
            self.bit_info = _generate_fp_dict(smi=self.smi, fp_type=self.fp_type, n_bits=self.n_bits,
                                              radius=self.radius, max_path=self.max_path, chirality=self.chirality,
                                              **kwargs)

    def visualize_fp(self, smi: Optional[str] = None, bit_id: Union[str, list] = None, n_cols: int = 3, **kwargs):
        """
        Draw specific bit_id for a given molecule.
        :param smi: Optional[str]
            Query molecule smiles. If None is given, it will default to the smiles used in class initialization.
        :param bit_id: Union[str, list]
            Render a specific bit id for a given molecule.
        :param n_cols: int
            The number of columns when visualizing the bits.
        :param kwargs:
            Keyword arguments for molecular fingerprints.
        :return:
        """
        # pull bit information
        bit_id, bit_info, mol = self._check_smi_and_bit_id(smi, bit_id, **kwargs)

        # draw fingerprint bit. The tuple contains molecule, bit query, and bit information.
        try:
            if self.fp_type == "morgan":
                tuple_info = [(mol, bit, bit_info) for bit in bit_id]
                fig = Draw.DrawMorganBits(
                    tuple_info,
                    molsPerRow=n_cols,
                    legends=[str(f"Bit: {bit}") for bit in bit_id],
                )
            elif self.fp_type == "rdkit":
                tuple_info = [(mol, bit, bit_info) for bit in bit_id]
                fig = Draw.DrawRDKitBits(
                    tuple_info,
                    molsPerRow=n_cols,
                    legends=[str(f"Bit: {bit}") for bit in bit_id],
                )
            else:
                return "Only 'morgan' or 'rdkit' fingerprints are supported!"
        except:
            raise ValueError("Issue with drawing molecule! Check bit_query and nBits!")

        return fig

    def highlight_bit(self, smi: Optional[str] = None, bit_id: Union[int, list] = None, format: str = 'png',
                      color: str = 'cadetblue', size: tuple = (300, 300), savepath: str = None, **kwargs):
        """
        Draw query molecule and highlight the corresponding fingerprint bit.
        :param smi: Optional[str]
            Query molecule smiles string. If None is given, it will default to the smiles used in class initialization.
        :param bit_id: Union[str, list]
            Query bit id to highlight.
        :param format: str
            Set the image format.
        :param color: str
            Set highlight color.
        :param size: tuple
            Set the figure size.
        :param savepath: str
            Set the filepath for the image.
        :param kwargs:
            Additional keyword arguments for generating fingerprint.
        :return:
        """
        # pull bit information
        bit_id, bit_info, mol = self._check_smi_and_bit_id(smi, bit_id, **kwargs)

        # extract atoms and bonds
        all_match_atoms = set()
        all_match_bonds = set()

        # identify matching bit IDs
        for bit in bit_id:
            if bit not in bit_info:  # skip if bit query not found
                warnings.warn(f"Bit {bit} is not present in this molecule.")
                continue

            # container for current bit query
            current_hit_atoms = set()
            current_hit_bonds = set()

            # extract atoms and bonds for bit query
            for center_atom, bit_radius in bit_info[bit]:
                if bit_radius == 0:
                    current_hit_atoms.add(center_atom)
                    continue

                env_bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, bit_radius, center_atom)
                current_hit_bonds.update(env_bonds)

                for bond_idx in env_bonds:
                    bond = mol.GetBondWithIdx(bond_idx)
                    current_hit_atoms.add(bond.GetBeginAtomIdx())
                    current_hit_atoms.add(bond.GetEndAtomIdx())

            # combine results
            all_match_atoms.update(current_hit_atoms)
            all_match_bonds.update(current_hit_bonds)

        # --- draw molecule ---
        if not all_match_atoms:
            print("No bits were found or highlighted. Returning original molecule.")
            return Draw.MolToImage(mol, size=size)

        # set draw style
        color = _convert_colors_to_rgba([color])[0]
        kwargs.setdefault("continuousHighlight", False)
        kwargs.setdefault("circleAtoms", False)
        kwargs.setdefault("highlightColour", color)
        kwargs.setdefault("highlightBondWidthMultiplier", 15)  # increase highlight lines

        # create option and apply draw style
        opts = Draw.MolDrawOptions()
        for key, value in kwargs.items():
            if hasattr(opts, key):
                setattr(opts, key, value)
            # else:
            #     print(f"Bit '{key}' is not a valid MolDrawOption and was ignored.")

        # check image type and savepath
        if savepath is not None:
            import os
            file_extension = os.path.splitext(savepath)[1].lower()
            if format.lower() == 'png':
                if file_extension != '.png':
                    raise ValueError(f"Image format is PNG and savepath does not match! {savepath}")
            elif format.lower() == 'svg':
                raise ValueError(f"Image format is SVG and savepath does not match! {savepath}")
            else:
                raise ValueError(f"Image must be 'png' or 'svg' format!")

        # generate image
        if format.lower() == 'png':
            # generate png image
            img = Draw.MolToImage(mol, highlightAtoms=all_match_atoms, highlightBonds=all_match_bonds, size=size,
                                  options=opts)
            if savepath:
                img.save(savepath)
            return img

        elif format.lower() == 'svg':
            # generate svg image
            drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
            drawer.SetDrawOptions(opts)
            drawer.DrawMolecule(mol, highlightAtoms=all_match_atoms, highlightBonds=all_match_bonds)
            drawer.FinishDrawing()
            img = drawer.GetDrawingText()
            if savepath:
                with open(savepath, 'w') as f:
                    f.write(img)
            return img

        else:
            print("Error: Format must be 'svg' or 'png'.")
            return None

    def _check_smi_and_bit_id(self, smi: str = None, bit_id: Union[int, list] = None, **kwargs):
        """Support function to check input smi and generate bit_info"""
        # Convert specific_bit to a list if it's not already a list
        if bit_id is None:
            raise ValueError("Need a bit query for molecular fingerprint!")
        elif not isinstance(bit_id, list):
            bit_id = [bit_id]
        elif isinstance(bit_id, list):
            pass
        else:
            raise ValueError("Maybe an issue with the bit_id?")

        if smi is None:
            smi = self.smi
            bit_info = self.bit_info
            mol = Chem.MolFromSmiles(smi)
        elif smi is None and self.smi is None:
            raise ValueError("Cannot find molecule 'smi' string!")
        else:
            mol = Chem.MolFromSmiles(smi)
            # get fp_dict for smi, collect params before using method
            all_params = {'smi': smi, 'fp_type': self.fp_type, 'n_bits': self.n_bits, 'radius': self.radius,
                          'max_path': self.max_path, 'chirality': self.chirality, **kwargs}
            bit_info = _generate_fp_dict(**all_params)
            # reset bit_info for render_bit()
            self.bit_info = bit_info
        return bit_id, bit_info, mol

    def render_bit(self):
        """An interactive method to render query fingerprint bits. Only works in Jupyter Notebooks"""
        from ipywidgets import widgets
        dropdown = widgets.Dropdown(
            options=self.bit_info.keys(),
            description="Select Bit:",
            style={"description_width": "initial"}
        )

        # wrapper method to draw bit
        def draw_bit(index):
            bit_query = index
            return self.visualize_fp(bit_id=bit_query)

        widgets.interact(draw_bit, index=dropdown)

    def structure_heatmap_shap(self, mol_idx, smi: str = None, colors: list = ['cadetblue', 'indianred'],
                               num_feat: int = 2, savepath: str = None):
        combined, feat_order = self._process_shap_values(shap_type="value", index=mol_idx)
        # get top features
        top_features = feat_order[:20]
        combined = combined[combined["Feature"].isin(top_features)].copy()
        # sort by top features
        combined["Feature"] = pd.Categorical(combined["Feature"], categories=top_features, ordered=True)
        plot_data = combined.sort_values("Feature")
        # overwrite str color param
        if not isinstance(colors, list) or len(colors) < 2:
            raise ValueError("Must provide a list of colors or a list of two colors!")

        # extract features
        feats = plot_data.index.tolist()
        feats = feats[:num_feat]
        feat_value = plot_data['SHAP value'].tolist()
        feat_value = feat_value[:num_feat]

        # # for debugging
        # print(feats)
        # print(feat_value)

        img = self._highlight_bit_heatmap(smi=smi, bit_ids=feats, shap_values=feat_value, colors=colors, format='png',
                                          savepath=savepath)
        return img

    def _highlight_bit_heatmap(self, smi: Optional[str] = None, bit_ids: list = None, shap_values: list = None,
                               format: str = 'png', colors: list = ['cadetblue', 'indianred'],
                               size: tuple = (400, 400), savepath: str = None, include_colorbar: bool = True, **kwargs):
        """
        Draw query molecule and highlight the corresponding fingerprint bits as a heatmap,
        with an optional color bar.
        """
        if len(bit_ids) != len(shap_values):
            raise ValueError("bit_ids and shap_values must be the same length.")

        # pull bit information (assuming this method returns (query_smi, bit_info, mol))
        _, bit_info, mol = self._check_smi_and_bit_id(smi, bit_ids, **kwargs)

        # 1. Accumulate SHAP values for atoms and bonds
        atom_weights = defaultdict(float)
        bond_weights = defaultdict(float)

        for bit, shap_val in zip(bit_ids, shap_values):
            if bit not in bit_info:
                warnings.warn(f"Bit {bit} is not present in this molecule.")
                continue

            for center_atom, bit_radius in bit_info[bit]:
                if bit_radius == 0:
                    atom_weights[center_atom] += shap_val
                    continue

                env_bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, bit_radius, center_atom)
                for bond_idx in env_bonds:
                    bond = mol.GetBondWithIdx(bond_idx)
                    bond_weights[bond_idx] += shap_val
                    # Distribute the weight to the atoms connected by the bond
                    atom_weights[bond.GetBeginAtomIdx()] += shap_val
                    atom_weights[bond.GetEndAtomIdx()] += shap_val

        if not atom_weights:
            print("No bits were found. Returning original molecule.")
            return Draw.MolToImage(mol, size=size)

        # 2. Create a Colormap  #todo set color scale
        # Map colors[1] (negative) -> White (0) -> colors[0] (positive)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "shap_cmap", [colors[1], "white", colors[0]]
        )

        # Normalize to a fixed threshold (70th percentile) so colors are more intense
        all_abs = [abs(v) for v in atom_weights.values()] + [abs(v) for v in bond_weights.values()]
        if all_abs:
            # Using 70th percentile to stretch the color intensity for more visible highlights
            max_val = float(np.percentile(all_abs, 70)) if len(all_abs) > 1 else all_abs[0]
            if max_val == 0:
                max_val = 1.0
        else:
            max_val = 1.0

        norm = mcolors.Normalize(vmin=-max_val, vmax=max_val)

        # 3. Generate color dictionaries for RDKit
        atom_colors = {idx: cmap(norm(val)) for idx, val in atom_weights.items()}
        bond_colors = {idx: cmap(norm(val)) for idx, val in bond_weights.items()}

        # --- Draw Molecule ---
        if format.lower() == 'png':
            try:
                drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
            except AttributeError:
                raise ImportError("RDKit was not built with Cairo support. Please export as SVG instead.")
        elif format.lower() == 'svg':
            drawer = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
        else:
            raise ValueError("Format must be 'svg' or 'png'.")

        opts = drawer.drawOptions()
        opts.continuousHighlight = True
        opts.highlightBondWidthMultiplier = 15
        opts.highlightRadius = 0.3
        opts.clearBackground = True
        opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))  # white background

        for key, value in kwargs.items():
            if hasattr(opts, key):
                setattr(opts, key, value)

        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(atom_colors.keys()),
            highlightAtomColors=atom_colors,
            highlightBonds=list(bond_colors.keys()),
            highlightBondColors=bond_colors
        )
        drawer.FinishDrawing()
        img_data = drawer.GetDrawingText()

        from io import BytesIO
        from PIL import Image
        from matplotlib.cm import ScalarMappable

        # --- Image Processing & Color Bar Generation ---
        if format.lower() == 'png':
            mol_img = Image.open(BytesIO(img_data))

            if include_colorbar:
                # Generate the color bar image using Matplotlib
                # Reduced width to 0.5 for a much thinner colorbar
                fig, ax = plt.subplots(figsize=(0.5, size[1] / 100), dpi=100)
                sm = ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])

                # Draw color bar taking up the full axis (cax)
                cbar = fig.colorbar(sm, cax=ax)
                cbar.set_label('SHAP Value', rotation=270, labelpad=15)

                # Save the color bar to a buffer with a transparent background
                cbar_buf = BytesIO()
                plt.savefig(cbar_buf, format='png', bbox_inches='tight', transparent=True)
                cbar_buf.seek(0)
                cbar_img = Image.open(cbar_buf)
                plt.close(fig)

                # Create a new blank white canvas large enough for both
                total_width = mol_img.width + cbar_img.width + 10  # 10px padding
                max_height = max(mol_img.height, cbar_img.height)
                combined_img = Image.new('RGB', (total_width, max_height), 'white')

                # Paste the molecule and the color bar
                combined_img.paste(mol_img, (0, (max_height - mol_img.height) // 2))
                # Paste using cbar_img as its own transparency mask
                combined_img.paste(cbar_img, (mol_img.width + 10, (max_height - cbar_img.height) // 2), cbar_img)
                final_img = combined_img
            else:
                final_img = mol_img

            if savepath:
                # If saving as PNG, ensure 300 DPI
                if savepath.lower().endswith('.png'):
                    final_img.save(savepath, dpi=300)
                else:
                    final_img.save(savepath)

            return final_img

        elif format.lower() == 'svg':
            # Native SVG combination is complex, so we just return the molecule for SVG.
            if savepath:
                with open(savepath, 'w') as f:
                    f.write(img_data)
            return img_data


def _generate_fp_dict(smi, fp_type, n_bits, radius, max_path, chirality, **kwargs):
    """Generate fp dictionary"""
    # Convert smiles to rdkit mol
    try:
        mol = Chem.MolFromSmiles(smi)
    except:
        raise ValueError("SMILES input is not a valid SMILES string!")

    # Generate molecular fingerprint
    if fp_type == "morgan":
        ao = AllChem.AdditionalOutput()
        ao.CollectBitInfoMap()
        fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits,
                                                                 includeChirality=chirality)
        fp_generator.GetFingerprint(mol, additionalOutput=ao)

        # get bit info
        bit_info = ao.GetBitInfoMap()
        return bit_info
    elif fp_type == "rdkit":
        ao = AllChem.AdditionalOutput()
        ao.CollectBitPaths()
        fp_generator = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=n_bits, maxPath=max_path, **kwargs)
        fp_generator.GetFingerprint(mol, additionalOutput=ao)
        bit_info = ao.GetBitPaths()
        return bit_info

    else:
        return f"Issue drawing {fp_type} bits!"


def _convert_colors_to_rgba(color_list, bond=True, bubble=False):
    """
    Support function to convert color names or hex codes into RGB tuples for RDKit format.
    :param color_list: list
        List of colors. Can be color names or color hex codes.
    :param bond: bool
        Set the transparency of the bond highlights
    :return:
    """
    rgba_colors = []

    for color in color_list:
        try:
            if bond is not True:
                # Convert color name or hex to RGB tuple
                rgb = mcolors.to_rgb(color)
                # Add the corresponding transparency value (alpha)
                rgba = rgb
                rgba_colors.append(rgba)
            else:
                # Bond highlights must be less transparent.
                # Adjusted to 0.5 instead of 0.2
                # Convert color name or hex to RGB tuple
                rgb = mcolors.to_rgb(color)
                # Add the corresponding transparency value (alpha)
                rgba = rgb
                rgba_colors.append(rgba)
        except ValueError:
            print(f"Invalid color format: {color}")

    return rgba_colors


if __name__ == "__main__":
    import doctest

    doctest.testmod()
