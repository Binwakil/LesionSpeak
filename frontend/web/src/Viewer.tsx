import { useEffect, useRef, useState } from "react";
import { DRAG_MODE, MULTIPLANAR_TYPE, Niivue, SHOW_RENDER, SLICE_TYPE } from "@niivue/niivue";

export type SliceView = "axial" | "coronal" | "sagittal" | "multiplanar";

const SLICE: Record<SliceView, SLICE_TYPE> = {
  axial: SLICE_TYPE.AXIAL,
  coronal: SLICE_TYPE.CORONAL,
  sagittal: SLICE_TYPE.SAGITTAL,
  multiplanar: SLICE_TYPE.MULTIPLANAR,
};

interface Props {
  url: string;
  view: SliceView;
  radiological: boolean;
  /** Axial position as a fraction of the canonical (RAS) volume height; changes with nonce. */
  jump: { z: number; nonce: number } | null;
  onLocation: (text: string) => void;
}

/** The uploaded MRI in a WebGL viewer (NiiVue). Drag adjusts contrast; scroll moves slices. */
export function Viewer({ url, view, radiological, jump, onLocation }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const nvRef = useRef<Niivue | null>(null);
  const [state, setState] = useState<"loading" | "ready" | string>("loading");
  const onLocationRef = useRef(onLocation);
  onLocationRef.current = onLocation;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const nv = new Niivue({
      backColor: [0.035, 0.043, 0.06, 1],
      crosshairColor: [0.22, 0.71, 0.86, 0.85],
      crosshairWidth: 1,
      isRadiologicalConvention: radiological,
      multiplanarShowRender: SHOW_RENDER.ALWAYS,
      dragMode: DRAG_MODE.contrast,
      textHeight: 0.04,
      isOrientCube: false,
    });
    let cancelled = false;
    const observer = new ResizeObserver(() => nvRef.current?.resizeListener());
    observer.observe(wrapRef.current!);
    nv.attachToCanvas(canvas)
      .then(() => {
        nv.onLocationChange = (raw) => {
          const loc = raw as { mm: number[]; vox: number[]; values?: { value: number }[] };
          const mm = loc.mm.slice(0, 3).map((v) => v.toFixed(0)).join(", ");
          const value = loc.values?.[0]?.value;
          onLocationRef.current(`RAS ${mm} mm · voxel ${loc.vox.join(", ")}${value != null ? ` · intensity ${Number(value).toFixed(1)}` : ""}`);
        };
        nvRef.current = nv;
        return nv.loadVolumes([{ url, name: "volume.nii.gz", colormap: "gray" }]);
      })
      .then(() => {
        if (cancelled) return;
        nv.setSliceType(SLICE[view]);
        setState("ready");
      })
      .catch((err: Error) => !cancelled && setState(err.message || "Could not display this volume"));
    return () => {
      cancelled = true;
      observer.disconnect();
      try {
        nv.cleanup();
      } catch {
        /* older builds */
      }
      canvas.getContext("webgl2")?.getExtension("WEBGL_lose_context")?.loseContext();
      nvRef.current = null;
    };
  }, [url]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || state !== "ready") return;
    nv.setSliceType(SLICE[view]);
    if (view === "multiplanar") nv.setMultiplanarLayout(MULTIPLANAR_TYPE.GRID);
  }, [view, state]);

  useEffect(() => {
    if (nvRef.current && state === "ready") nvRef.current.setRadiologicalConvention(radiological);
  }, [radiological, state]);

  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || !jump || state !== "ready") return;
    const [x, y] = nv.scene.crosshairPos;
    nv.scene.crosshairPos = [x, y, Math.min(Math.max(jump.z, 0), 1)] as typeof nv.scene.crosshairPos;
    nv.drawScene();
    nv.createOnLocationChange();
  }, [jump?.nonce, state]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div ref={wrapRef} className="viewport">
      <canvas ref={canvasRef} />
      {radiological && <div className="viewport-orient">R ⟷ L</div>}
      {state === "loading" && <div className="viewport-overlay">Loading volume…</div>}
      {state !== "loading" && state !== "ready" && <div className="viewport-overlay viewport-error">{state}</div>}
    </div>
  );
}
