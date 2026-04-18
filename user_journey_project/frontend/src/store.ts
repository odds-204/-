import { create } from 'zustand'

type AnalysisState = {
  overview: any | null
  network: any | null
  clusters: any | null
  setOverview: (data: any) => void
  setNetwork: (data: any) => void
  setClusters: (data: any) => void
}

export const useAnalysisStore = create<AnalysisState>((set) => ({
  overview: null,
  network: null,
  clusters: null,
  setOverview: (overview) => set({ overview }),
  setNetwork: (network) => set({ network }),
  setClusters: (clusters) => set({ clusters }),
}))
