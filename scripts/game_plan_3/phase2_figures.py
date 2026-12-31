"""Seven figures for the controlled study. No changes to the simulator."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from .phase2_tables import PRIMARY, POLICIES, MAPS

NAVY, TEAL, ORANGE = "#183455", "#007d76", "#c65928"
COLORS = [NAVY,"#8a69aa",TEAL,ORANGE,"#a1436e","#577c93"]


def draw(out, rasters, perf, hist, weighted, curves, outputs):
    folder = out/"figures"
    folder.mkdir()
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.titleweight":"bold", "font.size":11,
                         "axes.titlecolor":NAVY, "axes.labelcolor":NAVY})

    def save(fig, name):
        fig.savefig(folder/(name+".png"), dpi=160, bbox_inches="tight", pad_inches=.2)
        plt.close(fig)

    for num,other,label in [("01",hist,"Sampled"),("06",weighted,"Reference weighted")]:
        fig,axes = plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
        fig.suptitle("Detection on C1-C6   /   "+label+" compared with exact selected targets",
                     fontweight="bold",color=NAVY)
        for ax,group in zip(axes,[POLICIES[:4]+("S6",), ("C-C",)]):
            for i,p in enumerate(group):
                a,b = (100*v[PRIMARY][p]["detection"] for v in (perf,other))
                ax.plot([a,b],[i,i],lw=2,color="#c2ccd6")
                for value,col,dy in [(a,NAVY,.13),(b,ORANGE,-.19)]:
                    ax.scatter(value,i,color=col,s=50,zorder=3)
                    ax.text(value,i+dy,f"{value:.2f}%",ha="center",fontsize=9,color=col)
            ax.set_yticks(range(len(group)),group)
            ax.set_ylim(-.55,len(group)-.45)
            ax.margins(x=.22)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=2 if len(group)==1 else 0))
            ax.grid(axis="x",alpha=.16)
            ax.set_xlabel("Exact selected targets (blue)   /   "+label+" (orange)",fontsize=9)
        save(fig,num+"_comparison")

    fig,axes = plt.subplots(1,2,figsize=(14,5.6),layout="constrained")
    for ax,source,title in zip(axes,[perf,weighted],["45 selected targets","Full grid with reference weights"]):
        values = np.array([[source[m][p]["detection"] for p in POLICIES] for m in MAPS])
        ax.imshow(values,aspect="auto",vmin=0,vmax=1,cmap="Blues")
        for (i,j),val in np.ndenumerate(values):
            ax.text(j,i,f"{val:.2%}",color="white" if val>.58 else NAVY,ha="center",va="center",fontsize=10)
        ax.set_xticks(range(6),POLICIES)
        ax.set_yticks(range(7),MAPS)
        ax.set_title(title,pad=15)
    fig.suptitle("Exact detection by initial map",fontweight="bold",color=NAVY)
    save(fig,"02_maps")

    fig,ax = plt.subplots(figsize=(10,4.6),layout="constrained")
    left = np.zeros(6)
    for band,col in zip(("0","1","2","3","4","5-9","10+"),
                        (ORANGE,"#f3bf75","#a3dcca",TEAL,NAVY,"#745990","#421d61")):
        values = [r["share"] for r in outputs["observation_opportunities"]
                  if r["scope"]==PRIMARY and r["band"]==band]
        ax.barh(POLICIES,values,left=left,label=band,color=col)
        left += values
    ax.set_xlim(0,1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=7,loc="upper center",bbox_to_anchor=(.5,-.08),frameon=False)
    ax.set_title("Available observations per target   /   270 matched cases",pad=14)
    save(fig,"03_opportunities")

    fig,ax = plt.subplots(figsize=(10,4.6),layout="constrained")
    parts = [r for r in outputs["paired_opportunity_analysis"] if r["scope"]==PRIMARY
             and r["count"] and r["contribution_detection_pp"]]
    total = 0.
    for i,r in enumerate(parts):
        diff = r["contribution_detection_pp"]
        ax.bar(i,diff,bottom=total,color=TEAL if diff>0 else ORANGE,width=.64)
        total += diff
        ax.plot([i+.32,i+.68],[total,total],color="#8497a9",ls=":")
        ax.text(i,total+(.4 if diff>0 else -.85),f"{diff:+.3f}",ha="center")
    ax.bar(len(parts),total,color=NAVY,width=.64)
    ax.text(len(parts),total-.85,f"{total:+.3f}",ha="center")
    ax.set_xticks(range(len(parts)+1),[r["category"].capitalize()+f" (n={r['count']})"
                  for r in parts]+["Overall"])
    ax.axhline(0,color=NAVY,lw=.8)
    ax.set_ylim(-16.6, 1.2)
    ax.set_ylabel("Detection difference (percentage points)")
    ax.set_title("S3 minus C-B   /   nonzero contributions on C1-C6",pad=14)
    save(fig,"04_contributions")

    fig,axes = plt.subplots(1,2,figsize=(12,5),sharey=True,layout="constrained")
    for ax,field in zip(axes,["coverage","detection"]):
        for i,p in enumerate(POLICIES):
            series = curves[PRIMARY,p]
            ax.step([r["distance"] for r in series],[r[field] for r in series],
                    where="post",label=p,lw=2 if p in ("C-B","S3") else 1.4,
                    color=COLORS[i],ls=["-",":","-","-","--","-."][i])
        ax.set(xlim=(0,20000),ylim=(0,1.02),xlabel="Distance from launch",
               xticks=[0,5000,10000,15000,20000])
        ax.set_title("First observation" if field=="coverage" else "Detection")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.18)
    axes[1].legend(ncol=3,loc="lower right",fontsize=9)
    fig.suptitle("C1-C6   /   cumulative results for a 20,000-unit mission",color=NAVY)
    save(fig,"05_curves")

    # Descriptive example chosen by largest selected-target scheduling loss.
    m = min(MAPS[1:],key=lambda m:perf[m]["S3"]["detection"]-perf[m]["C-B"]["detection"])
    fig,axes = plt.subplots(1,4,figsize=(13,3.8),layout="constrained")
    for ax,key,title in zip(axes,["C0",m],["Reference",m+" supplied prior"]):
        ax.imshow(rasters[key],vmin=0,vmax=max(rasters[m].max(),rasters["C0"].max()),cmap="viridis")
        ax.set_title(title)
    for ax,p in zip(axes[2:],["C-B","S3"]):
        im = ax.imshow(np.minimum(rasters[m+"_"+p],5),cmap="magma",vmin=0,vmax=5)
        ax.set_title(p+" observations")
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(axes[0].images[0],ax=axes[:2],shrink=.7,label="Cell probability",format="%.1e")
    fig.colorbar(im,ax=axes[2:],shrink=.7,ticks=range(6)).set_ticklabels(["0","1","2","3","4","5+"])
    fig.suptitle("Largest selected-target S3 loss relative to C-B   /   "+m,color=NAVY)
    save(fig,"07_spatial")
