/**
 * Yalnızca en son başlatılan analiz isteğinin sonuçlarını uygulayan sıra denetleyici.
 * Geç biten eski bir isteğin ekranı ezmesini veya `busy` durumunu erken kapatmasını önler.
 */
export interface RunCallbacks<T> {
  onStart: () => void;
  onSuccess: (value: T) => void;
  onError: (err: unknown) => void;
  onFinish: () => void;
}

export class LatestRequestGate {
  private latestId = 0;

  next(): number {
    this.latestId += 1;
    return this.latestId;
  }

  isCurrent(id: number): boolean {
    return id === this.latestId;
  }

  async run<T>(
    task: (isCurrent: () => boolean) => Promise<T>,
    cb: RunCallbacks<T>,
  ): Promise<boolean> {
    const id = this.next();
    const current = () => this.isCurrent(id);
    cb.onStart();
    try {
      const value = await task(current);
      if (!current()) return false;
      cb.onSuccess(value);
      return true;
    } catch (err) {
      if (!current()) return false;
      cb.onError(err);
      return false;
    } finally {
      if (current()) cb.onFinish();
    }
  }
}
